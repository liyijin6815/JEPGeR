"""Build semantic embeddings and sided measurement conditions from a report."""

from collections import OrderedDict
import re

import numpy as np
import torch

from .report_parser import clean_brain_text, parse_report
from .strip_ventricle_metrics import strip_ventricle_metrics


_CLAUSE = re.compile(r"[^，,。；;\n]+")


def parse_sentences(findings, diagnosis):
    """Keep original report clauses and attach V5's normalized clinical evidence."""
    parsed = parse_report(findings, diagnosis)
    sentences = []
    for source, original in (("findings", findings), ("diagnosis", diagnosis)):
        observations = [o for o in parsed["observations"] if o["field"] == source]
        used = set()
        clause_index = 0
        for match in _CLAUSE.finditer(original):
            raw = match.group()
            text = raw.strip(" \t：:、")
            if not text:
                continue
            start = match.start() + raw.index(text)
            observation = None
            for index, candidate in enumerate(observations):
                if index not in used and candidate["text"] in text:
                    observation = candidate
                    used.add(index)
                    break
            sentences.append({
                "id": f"{source}:{clause_index:03d}",
                "source": source,
                "text": text,
                "start": start,
                "end": start + len(text),
                "normalized_text": observation["text"] if observation else "",
                "status": observation["status"] if observation else "excluded",
                "weight": observation["weight"] if observation else 0.0,
                "valid": observation is not None,
            })
            clause_index += 1
    return sentences


FIELDS = ("findings", "diagnosis")


def clean_pair(findings, diagnosis):
    return tuple(strip_ventricle_metrics(part or "") for part in (findings, diagnosis))


def queries_for(pair):
    findings, diagnosis = pair
    global_text = [
        clean_brain_text(findings)[0] or "未提供脑部所见",
        clean_brain_text(diagnosis)[0] or "未提供脑部诊断",
    ]
    sentences = [s for s in parse_sentences(findings, diagnosis) if s["valid"]]
    return list(zip(FIELDS, global_text)) + [(s["source"], s["normalized_text"]) for s in sentences]


def encode_pair(encoder, pair):
    queries = queries_for(pair)
    vectors = encode_window(encoder, [queries], OrderedDict())
    return torch.stack([vectors[query] for query in queries])


def encode_window(encoder, windows, recent):
    keys = list(dict.fromkeys(key for queries in windows for key in queries))
    result = {}
    for field in FIELDS:
        missing = []
        for key in keys:
            if key[0] != field:
                continue
            if key in recent:
                result[key] = recent[key]
                recent.move_to_end(key)
            else:
                missing.append(key)
        missing.sort(key=lambda key: len(key[1]))
        embedded = encoder.encode([key[1] for key in missing], field)
        for key, vector in zip(missing, embedded, strict=True):
            result[key] = recent[key] = vector.clone()
    while len(recent) > 8192:
        recent.popitem(last=False)
    return result


PROTOCOLS=[
    ('RLV_A','右侧脑室宽度（轴位）','lateral_ventricle','right','width',2),
    ('LLV_A','左侧脑室宽度（轴位）','lateral_ventricle','left','width',2),
    ('RLV_C','右侧脑室宽度（冠状位）','lateral_ventricle','right','width',1),
    ('LLV_C','左侧脑室宽度（冠状位）','lateral_ventricle','left','width',1),
    ('BBD','颅骨双顶径','skull','unspecified','diameter',1),
    ('CBD','脑实质双顶径','brain_parenchyma','unspecified','diameter',1),
    ('TCD','小脑横径','cerebellum','unspecified','diameter',1),
    ('FOD','额枕径','brain_parenchyma','unspecified','diameter',0),
    ('AVD','蚓部前后径','vermis','unspecified','diameter',0),
    ('VH','蚓部高度','vermis','unspecified','length',0),
    ('CCL','胼胝体长度','corpus_callosum','unspecified','length',0),
]


def match_constraints(constraints,measurement):
    """Bind only a specified structure/side/protocol; never substitute a gap."""
    matches=[];coverage=[]
    for index,c in enumerate(constraints):
        names=[];text=c.get('text','')
        if c.get('usable_numeric_supervision',True) and len(c['values_mm'])==1:
            if c['structure']=='lateral_ventricle' and c['metric']=='width' and c['side'] in ('left','right'):
                view='C' if '冠状' in text else 'A'
                names=[('LLV_' if c['side']=='left' else 'RLV_')+view]
            elif c['side']=='unspecified':
                if c['structure']=='cerebellum' and c['metric']=='diameter' and '横径' in text:names=['TCD']
                elif c['structure']=='corpus_callosum' and c['metric']=='length':names=['CCL']
                elif c['structure']=='vermis' and c['metric']=='diameter' and '前后径' in text:names=['AVD']
                elif c['structure']=='skull' and c['metric']=='diameter' and '双顶径' in text:names=['BBD']
                elif c['structure']=='brain_parenchyma' and c['metric']=='diameter':
                    if '双顶径' in text:names=['CBD']
                    elif '额枕径' in text:names=['FOD']
        rows=[r for r in measurement['measurements'] if r['name'] in names and r['in_bounds'] and r.get('side_order_consistent',True)]
        if len(rows)==1:
            row=rows[0]
            matches.append({'constraint':index,**{k:c[k] for k in ('structure','side','metric')},
                'point_pairs_voxel':[row['point_pair_input_voxel']], 'source_validated':False,
                'source':'source_HLA_only_singlepoint/'+row['name'],
                'protocol':row['name'],'protocol_note':'侧脑室未注明切面时先采用轴位结果，仍需确认测量约定' if row['name'].endswith('_A') and '轴' not in text else ''})
        coverage.append({'constraint':index,'protocol':rows[0]['name'] if len(rows)==1 else None,
                         'status':'measured_not_calibrated' if len(rows)==1 else 'unsupported_or_ambiguous'})
    return matches,coverage


def protocol_targets(constraints):
    # Use the same structure/side/measurement mapping as post-generation checks.
    dummy={'measurements':[{'name':p[0],'in_bounds':True,'point_pair_input_voxel':[[0,0,0],[1,0,0]]} for p in PROTOCOLS]}
    matches,_=match_constraints(constraints,dummy);values={}
    for item in matches:
        c=constraints[item['constraint']]
        values.setdefault(item['protocol'],[]).append(c['values_mm'][0])
    targets=torch.zeros(11);mask=torch.zeros(11,dtype=torch.bool);conflicts=[]
    for i,p in enumerate(PROTOCOLS):
        found=values.get(p[0],[])
        if not found:continue
        if max(found)-min(found)>.1:conflicts.append(p[0]);continue
        targets[i]=float(np.mean(found));mask[i]=True
    return targets,mask,conflicts


def report_targets(findings, diagnosis, *, known_for_roi=None):
    parsed = parse_report(findings, diagnosis)
    values, available, _ = protocol_targets(parsed["constraints"])
    # The two scalar slots use the established axial report-to-HLA convention.
    # Do not merge explicit coronal values or measurements with ambiguous sides.
    order = [1, 0]
    widths, valid = values[order], available[order]
    valid = valid & torch.isfinite(widths) & (widths > 0)
    active = valid if known_for_roi is None else known_for_roi
    severity = torch.zeros(8)
    lateral = torch.zeros(2)
    for observation in parsed["observations"]:
        label = observation["tissue_id"]
        if not label or observation["status"] != "abnormal":
            continue
        wording = observation["text"]
        grade = 2.0 if re.search("重度|明显|显著|严重", wording) else (
            .5 if re.search("轻度|稍|略|轻微", wording) else 1.0)
        if label == 4 and observation["structure"] in ("lateral_ventricle", "ventricles_unspecified"):
            side = observation["side"]
            for index, name in enumerate(("left", "right")):
                if side in (name, "bilateral", "unspecified") and not active[index]:
                    lateral[index] = max(float(lateral[index]), grade)
        else:
            severity[label] = max(float(severity[label]), grade)
    return widths, valid, torch.cat((severity, lateral))
