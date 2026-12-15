"""Brain-only clinical evidence with explicit negation, anatomy and millimetres."""
import re
import torch
from .text_encoder import clean_text

VERSION='brain_evidence_v5_1'
# Preserve the parser used by completed V5 checkpoints. The revised entry point
# is explicit until text caches and their dependent training stages are rebuilt.
REVISION_VERSION='brain_evidence_v5_2_candidate'
# Fine entities are report concepts, not extra segmentation channels.
ENTITIES=[
 ('external_csf',1,('脑外脑脊液','外部脑脊液','蛛网膜下腔','枕大池','颅后窝池','后颅窝池','脑外CSF')),
 ('cortex',2,('皮层灰质','大脑皮层','皮层','皮质','灰质')),
 ('white_matter',3,('脑白质','白质')),
 ('lateral_ventricle',4,('侧脑室','三角区')),
 ('third_ventricle',4,('第三脑室','三脑室')),
 ('fourth_ventricle',4,('第四脑室','四脑室')),
 ('cavum',4,('透明隔腔','透明隔')),
 ('cerebellum',5,('小脑半球','小脑')),
 ('vermis',5,('小脑蚓部','小脑蚓','蚓部')),
 ('deep_grey',6,('深部灰质','基底节','豆状核','丘脑')),
 ('brainstem',7,('脑干','中脑','脑桥','延髓')),
 ('corpus_callosum',0,('胼胝体',)),
 ('brain_parenchyma',0,('脑实质','大脑半球','脑中线','中线结构','脑部','颅脑')),
 ('skull',0,('颅骨','枕骨','头颅')),
 ('lesion',0,('囊性灶','囊肿','占位','病灶','结节','肿块')),
 ('ventricles_unspecified',4,('脑室',)),
]
SIDES=('unspecified','left','right','bilateral')
METRICS=('width','length','diameter','size','gap','unspecified')
SLOTS=len(ENTITIES)*len(SIDES)*len(METRICS)*3
MAX_CONSTRAINTS=24
CONSTRAINT_DIM=len(ENTITIES)+4+6+3+3+1
TERMS={term:i for i,(_,_,terms) in enumerate(ENTITIES) for term in terms}
ANATOMY=re.compile('|'.join(re.escape(t) for t in sorted(TERMS,key=len,reverse=True)))
OBSTETRIC=re.compile('宫内妊娠|单胎|双胎|头位|臀位|胎位|脐带|胎盘|宫颈|子宫|羊水|股骨|腹围|胎心|胎肺|胎肾|膀胱|肝脏|胃泡')
NEGATION=re.compile(r'未见(?:明显|明确|确切)?|无(?:明显|明确)?|不(?:明显)?|未(?:明显)?')
NORMAL=re.compile('对称|正常|居中|完整|未见|无明显|不宽|未增宽|未扩张|无异常')
ABNORMAL=re.compile('增宽|扩张|增大|缩小|缺如|缺失|发育不良|发育异常|异常信号|囊性灶|囊肿|占位|病灶|结节|肿块|偏移|积水|压迹|出血|梗死|疝|变薄|增厚|不对称|畸形|异常')
UNCERTAIN=re.compile('考虑|可能|疑似|可疑|不除外|待排|建议|结合|随访')
NUMBER=re.compile(r'(\d+(?:\.\d+)?(?:\s*[×xX*]\s*\d+(?:\.\d+)?){0,2})\s*(mm|cm|毫米|厘米)',re.I)
FINE_ANATOMY={'生发层':'germinal_matrix','生发基质':'germinal_matrix','生发区':'germinal_matrix',
              '室管膜下':'subependymal_region','尾丘沟':'caudothalamic_groove','尾状丘脑沟':'caudothalamic_groove'}
REVISION_TERMS={**TERMS,**{name:12 for name in FINE_ANATOMY}}
REVISION_ANATOMY=re.compile('|'.join(re.escape(t) for t in sorted(REVISION_TERMS,key=len,reverse=True)))
BRAIN_ANCHOR=re.compile('|'.join(re.escape(t) for t in sorted(
    [t for t,e in REVISION_TERMS.items() if e!=14],key=len,reverse=True)))
REVISION_OBSTETRIC=re.compile(OBSTETRIC.pattern+'|宫体|宫壁|肌壁间|肌瘤|附件区|卵巢')
SIGNAL_ABNORMAL=re.compile(ABNORMAL.pattern+'|稍高信号|稍低信号|信号稍高|信号稍低|信号增高|信号减低|信号降低|高信号影|低信号影|(?:局部|局灶|斑片状|点状|片状)[^，。；]{0,24}(?:高|低|混杂|不均匀)信号')
SEQUENCE=re.compile(r'T\s*([1I2])\s*W\s*[I1]?|T([12])加权',re.I)


def signal_description(clause):
    match=SEQUENCE.search(clause)
    sequence=('T'+(match.group(1) or match.group(2)).upper().replace('I','1')+'WI') if match else None
    intensity='high' if re.search('高信号|信号(?:稍|略)?高|信号增高',clause) else 'low' if re.search('低信号|信号(?:稍|略)?低|信号减低|信号降低',clause) else None
    if not intensity:return None
    return {'sequence':sequence,'intensity':intensity,'degree':'slight' if re.search('稍|略',clause) else 'unspecified',
            'source_text':clause.strip()}


def clean_brain_text(text,revision=False):
    age_cleaned,removed_age=clean_text(text)
    kept=[];removed=[];active=False
    for sentence in re.split(r'[。；;\n]+',age_cleaned):
        if not sentence.strip():continue
        active=False;parts=[];nonbrain_active=False
        for raw in re.split(r'[，,]+',sentence):
            clause=raw.strip(' \t：:、，,')
            if not clause:continue
            if revision:
                title=re.match(r'^[^：:]*?(?:MRI|磁共振)[^：:]*?扫描[：:]\s*(?:\d+\s*[、.．]\s*)?',clause,re.I)
                if title:
                    removed.append({'text':title.group(),'reason':'检查标题'});clause=clause[title.end():].strip()
                    if not clause:continue
            brain=bool((BRAIN_ANCHOR if revision else ANATOMY).search(clause) or re.search('胎儿脑|颅后窝|后颅窝',clause))
            if (REVISION_OBSTETRIC if revision else OBSTETRIC).search(clause) and not brain:
                removed.append({'text':clause,'reason':'明确的非脑部产科/其他器官描述'});active=False;nonbrain_active=True;continue
            if revision and nonbrain_active and not brain:
                removed.append({'text':clause,'reason':'非脑部句子的信号或尺寸续接描述'});continue
            if brain:nonbrain_active=False
            if not brain and re.fullmatch(r'.*(针对性|普通扫描|产前诊断咨询|MRI|磁共振).*',clause) and not active:
                removed.append({'text':clause,'reason':'检查标题或通用建议'});continue
            # Keep unknown clauses for review instead of deleting unrecognised disease.
            parts.append(clause);active=active or brain
        if parts:kept.append('，'.join(parts))
    return '。'.join(kept)+('。' if kept else ''),{'removed_age':removed_age,'removed_clauses':removed}


def status(clause,revision=False):
    positive=[]
    for hit in (SIGNAL_ABNORMAL if revision else ABNORMAL).finditer(clause):
        prefix=clause[max(0,hit.start()-7):hit.start()]
        if revision:
            prefix=re.split('但|然而|而|伴有',clause[:hit.start()])[-1][-20:]
        if not NEGATION.search(prefix):positive.append(hit.group())
    if positive:return 'uncertain' if UNCERTAIN.search(clause) else 'abnormal'
    if NORMAL.search(clause):return 'normal'
    return 'context'


def side_of(text,previous='unspecified'):
    hits=list(re.finditer('双侧|左右|左侧|右侧|左|右',text))
    if not hits:return previous
    value=hits[-1].group()
    return 'bilateral' if value in ('双侧','左右') else 'left' if value.startswith('左') else 'right'


def slot_id(entity,side,metric,dimension):
    return ((entity*4+SIDES.index(side))*6+METRICS.index(metric))*3+dimension


def parse_report(findings,diagnosis,revision=False):
    cleaned_findings,af=clean_brain_text(findings,revision);cleaned_diagnosis,ad=clean_brain_text(diagnosis,revision)
    anatomy=REVISION_ANATOMY if revision else ANATOMY;terms=REVISION_TERMS if revision else TERMS
    observations=[];constraints=[]
    for field,text in [('findings',cleaned_findings),('diagnosis',cleaned_diagnosis)]:
        for sentence in re.split(r'[。；;\n]+',text):
            entity=None;side='unspecified';context_status='context';location='';fine_structure='';subregion=''
            for clause in re.split(r'[，,]+',sentence):
                if not clause.strip():continue
                hits=list(anatomy.finditer(clause))
                if hits:
                    entity=terms[hits[-1].group()];side=side_of(clause,'unspecified')
                    fine_hits=[h for h in hits if h.group() in FINE_ANATOMY]
                    fine_structure=FINE_ANATOMY[fine_hits[-1].group()] if fine_hits else ''
                    subregion='anterior' if fine_hits and re.search('前份|前部|前段',clause) else 'posterior' if fine_hits and re.search('后份|后部|后段',clause) else ''
                else:side=side_of(clause,side)
                current=status(clause,revision)
                signal=signal_description(clause) if revision else None
                if current=='context' and not hits and not signal:current=context_status
                if hits or current!='context':context_status=current
                if '颅后窝' in clause or '后颅窝' in clause:location='posterior_fossa'
                tissue=ENTITIES[entity][1] if entity is not None else 0
                if entity==14 and location=='posterior_fossa':tissue=1
                observations.append({'field':field,'text':clause.strip(),'entity':entity,
                    'structure':ENTITIES[entity][0] if entity is not None else 'unresolved',
                    'tissue_id':tissue,'side':side,'status':current,'location':location})
                if revision:
                    observations[-1].update(fine_structure=fine_structure,subregion=subregion,signal=signal,
                        local_image_supervision='not_available' if fine_structure or signal else 'not_requested')
                for hit in NUMBER.finditer(clause):
                    unit=hit.group(2).lower();values=[float(v)*(10 if unit in ('cm','厘米') else 1) for v in re.split(r'\s*[×xX*]\s*',hit.group(1))]
                    before=clause[:hit.start()]
                    metric='gap' if re.search('间距|距离|与.*间|后缘.*枕骨',before) else 'size' if len(values)>1 or '大小' in before else 'diameter' if re.search('横径|直径|双顶径',before) else 'width' if '宽' in before else 'length' if '长' in before else 'unspecified'
                    ambiguous=bool('分别' in sentence and side=='bilateral')
                    related=list(dict.fromkeys(terms[h.group()] for h in anatomy.finditer(before)))
                    bound_entity=related[0] if metric=='gap' and len(related)>=2 else entity
                    usable=bound_entity is not None and metric!='unspecified' and not ambiguous
                    constraints.append({'entity':bound_entity,'structure':ENTITIES[bound_entity][0] if bound_entity is not None else 'unresolved',
                        'related_structures':[ENTITIES[k][0] for k in related] if metric=='gap' else [],
                        'tissue_id':tissue,'side':side,'metric':metric,'values_mm':values,'original_unit':unit,
                        'location':location,'field':field,'text':sentence.strip(),'status':current,
                        'usable_numeric_supervision':usable,'reason':'' if usable else '结构/测量类型/左右对应尚不明确',
                        'strict_geometry_status':'requires_landmark_or_validated_measurement_protocol'})
    # Diagnoses corroborate only matching structures; no case-wide abnormal flag.
    diagnosed={o['entity'] for o in observations if o['field']=='diagnosis' and o['status']=='abnormal' and o['entity'] is not None}
    for o in observations:
        o['diagnosis_supported']=o['field']=='findings' and o['entity'] in diagnosed
        if revision:
            o['diagnosis_supported']=o['field']=='findings' and any(
                d['field']=='diagnosis' and d['status']=='abnormal' and d['entity']==o['entity'] and o['entity'] is not None
                and d.get('fine_structure','')==o.get('fine_structure','')
                and (d['side']==o['side'] or d['side'] in ('unspecified','bilateral') or o['side']=='unspecified')
                and (not d.get('subregion') or not o.get('subregion') or d['subregion']==o['subregion']) for d in observations)
        if o['diagnosis_supported'] and o['status'] not in ('normal','abnormal'):o['status']='abnormal'
        o['weight']={'abnormal':4.0,'uncertain':1.0,'normal':0.05,'context':0.2}[o['status']]
    targets=torch.zeros(SLOTS);mask=torch.zeros(SLOTS);seen={};conflicts=[]
    for c in constraints:
        if not c['usable_numeric_supervision']:continue
        for d,value in enumerate(c['values_mm']):
            key=slot_id(c['entity'],c['side'],c['metric'],d)
            seen.setdefault(key,[]).append(value)
    for key,values in seen.items():
        if max(values)-min(values)>0.1:conflicts.append({'slot':key,'values_mm':values});continue
        targets[key]=values[0]/20;mask[key]=1
    tokens=torch.zeros(MAX_CONSTRAINTS,CONSTRAINT_DIM);token_mask=torch.zeros(MAX_CONSTRAINTS,dtype=torch.bool)
    for n,c in enumerate(constraints[:MAX_CONSTRAINTS]):
        if c['entity'] is None:continue
        feature=tokens[n];cursor=0;feature[c['entity']]=1;cursor+=len(ENTITIES)
        feature[cursor+SIDES.index(c['side'])]=1;cursor+=4
        feature[cursor+METRICS.index(c['metric'])]=1;cursor+=6
        for d,value in enumerate(c['values_mm']):feature[cursor+d]=value/20;feature[cursor+3+d]=1
        feature[-1]=float(c['usable_numeric_supervision']);token_mask[n]=True
    weights=torch.tensor([max((o['weight'] for o in observations if o['tissue_id']==k),default=.2) for k in range(1,8)])
    return {'cleaned_findings':cleaned_findings,'cleaned_diagnosis':cleaned_diagnosis,
            'audit':{'findings':af,'diagnosis':ad},'observations':observations,'constraints':constraints,
            'conflicts':conflicts,'parser_version':REVISION_VERSION if revision else VERSION,
            'tensors':{'numeric_targets':targets,'numeric_mask':mask,'constraint_tokens':tokens,'constraint_mask':token_mask,'tissue_weights':weights}}


def parse_report_revision(findings,diagnosis):
    """Reviewed signal/fine-anatomy parsing; no automatic update of saved caches."""
    return parse_report(findings,diagnosis,revision=True)
