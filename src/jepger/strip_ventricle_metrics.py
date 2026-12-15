"""Remove lateral ventricular width and degree from the Qwen text input."""

import re

# Keep punctuation as well as non-target text. A comma can continue a preceding
# ventricular measurement, but a sentence boundary resets that association.
BOUNDARY = re.compile(r"([，,](?![^（）()]*[）)])|。|；|;|\n|并(?=伴|见)|伴有|合并|而(?=第[三四]|小脑|胼胝体)|与(?=第[三四]))")
VENT = re.compile(r"(?:侧脑室|侧脑池|脑室(?:三角区|后角|前角|下角|颞角|体部|枕角|房部)|侧室(?:三角区|后角|前角|下角|颞角|体部|枕角|房部)?|三角区)")
GENERIC = re.compile(r"脑室(?!(?:内|旁|周)[^，,。；;]{0,10}(?:出血|囊肿|结节|异常信号))")
OTHER = re.compile(
    r"第?[三四34ⅢⅣ]脑室|(?:侧脑室|脑室)(?:周围|周边|旁|脉络丛|室管膜下)|"
    r"(?:侧脑室|脑室)内(?=[^，,。；;]{0,45}(?:囊|病灶|信号|出血|结节))|"
    r"室管膜下|异常裂隙|半球间裂|(?:长|短)T[12](?:WI)?信号|"
    r"透明隔|明隔腔|胼胝体|蚓部|小脑|脑干|中脑|延髓|脑桥|颅后窝|后颅窝|枕大池|"
    r"脑外间隙|蛛网膜下腔|脑沟|脑回|脑裂|外侧裂|皮层|皮质|白质|丘脑|"
    r"基底节|脑实质|脉络丛|囊肿|囊性|出血|病灶|结节|肿块|积液|"
    r"头围|双顶径|枕额径|小脑横径|颅脑|头颅|颅骨|羊水|宫颈|胎盘|腹围|股骨"
)
NUMBER = r"(?:\d+(?:[.．]\d+)?|[零〇一二两三四五六七八九十百]+(?:点[零〇一二两三四五六七八九]+)?)"
UNIT = r"(?:mm|cm|㎜|㎝|毫米|厘米|公分)"
QUANTITY = re.compile(
    rf"(?:(?:分别|依次|均|各|最宽|最大|最|较宽者|其)?\s*(?:测得|测量|内径|横径|前后径|直径|(?<![增扩变])宽(?:度|径|约|达|为)?)?\s*"
    rf"(?:处)?(?:约为|约|达|为|在|近|至|小于|大于|不超过|低于|高于|≤|≥|[<>＜＞=≈～~])?\s*)"
    rf"{NUMBER}\s*(?:{UNIT}\s*(?=[~～—–－\-/至到×xX*、])|(?=[~～—–－\-/至到×xX*、\d])|)"
    rf"(?:\s*[~～—–－\-/至到×xX*、]\s*{NUMBER}\s*(?:{UNIT})?)*"
    rf"\s*(?:{UNIT})?(?:左右|之间|上下)?", re.I
)
MEASURE_CONTEXT = re.compile(r"宽|径|大小|测值|测量|分别|增宽|扩张|扩宽|扩大型")
DEGREE = r"(?:极重度|轻中度|中重度|轻[至到~～—–－-]中度|中[至到~～—–－-]重度|(?:轻|中|重|严重|极重)(?:[（(][+＋-][）)])?度|轻微|稍显|略显|略有|稍有|显著|明显|严重|轻|略|稍)"
GEOMETRY = r"(?:扩张|增宽|扩宽|增大|扩大|变宽|宽大|饱满|丰满|不对称|扩[大宽]|宽(?!约|为|度|径))"
DEGREE_BEFORE = re.compile(rf"{DEGREE}(?=(?:呈|性|的|地)?\s*{GEOMETRY})")
DEGREE_AFTER = re.compile(rf"({GEOMETRY})(?:程度)?(?:为|呈|达|较)?\s*[（(]?(?:{DEGREE})(?:[）)]|(?=\s|$|[。；、，,:：]))")
BARE_DEGREE = re.compile(rf"^\s*[（(]?{DEGREE}[）)]?\s*$")
SUBREGION = re.compile(r"^(?:\s|双侧|两侧|左侧|右侧|横轴位?|横断位?|轴位|冠状位|斜冠状位|矢状位|最宽位于|其)*(?:体部|后角|前角|下角|颞角|[上下]?枕角|房部|三角(?:区)?)")
INHERITED = re.compile(
    rf"^(?:\s|左侧|右侧|双侧|两侧|较|比|更|稍|呈)*(?:{DEGREE})?(?:{GEOMETRY}|最宽位于)"
)
VENTRICULAR_SHAPE = re.compile(r"^\s*呈(?:泪滴|水滴|平行)状?\s*$")
SIDE_DEGREE = re.compile(rf"^\s*(?:左侧|右侧|双侧|两侧)\s*(?:较)?{DEGREE}\s*$")
PREFIX = re.compile(r"^[\s左侧右双两分别均其较者最大最宽宽度径值长约为达轴位横断冠状矢测处：:（(、+≤≥<>=]*$")
UNIT_RE = re.compile(UNIT, re.I)
MISSING = re.compile(r"^(?:[\s左侧右双两内宽径值约测量得直前后横最大均分别至达上下为各者较轴位断冠状矢处：:、（()）=＋+\-~～/—\d.．]+|)$")


def strip_target(segment, *, continuation=False):
    def amount(match):
        raw = match.group()
        if UNIT_RE.search(raw) or (MEASURE_CONTEXT.search(segment) or continuation) and re.search(r"\d", raw):
            start, end = match.span()
            if not UNIT_RE.search(raw) and (re.match(r"孕|T[12]", segment[max(0, start - 2):], re.I)
                                              or re.match(r"周|天|日|号|期|型|级|次", segment[end:])):
                return raw
            return ""
        return raw

    value = QUANTITY.sub(amount, segment)
    value = DEGREE_BEFORE.sub("", value)
    value = DEGREE_AFTER.sub(r"\1", value)
    value = re.sub(r"[（(][\s、/]*[）)]", "", value)
    value = re.sub(r"[（(][\s，,、/：:左右侧双两分别均各]*[）)]", "", value)
    return value.rstrip("：:") if value != segment else value


def strip_ventricle_metrics(text):
    parts = BOUNDARY.split(text)
    changed = list(parts)
    active = False
    for index in range(0, len(parts), 2):
        original = parts[index]
        excluded = list(OTHER.finditer(original))
        lateral = [hit for hit in VENT.finditer(original)
                   if not any(other.start() <= hit.start() < other.end() for other in excluded)]
        ventricular = lateral + [hit for hit in GENERIC.finditer(original)
                                 if not any(other.start() <= hit.start() < other.end()
                                            for other in (*excluded, *lateral))]
        part = SUBREGION.match(original)
        if active and part and all(part.start() < hit.start() for hit in (*ventricular, *excluded)):
            ventricular.append(part)
        compact = sorted([(hit.start(), 0) for hit in ventricular] +
                         [(hit.start(), 1) for hit in excluded])
        if compact:
            first, _ = compact[0]
            value = original[:first]
            for (start, kind), (end, _) in zip(compact, compact[1:] + [(len(original), -1)]):
                segment = original[start:end]
                # Keep the next structure's side/degree prefix with that structure.
                suffix = ""
                if end < len(original):
                    connector = re.search(
                        rf"(?:及|和|或|与|并|但|伴)(?:双侧|两侧|左侧|右侧)?(?:{DEGREE})?$", segment)
                    if connector:
                        segment, suffix = segment[:connector.start()], connector.group()
                if kind == 0:
                    segment = strip_target(segment)
                value += segment + suffix
            # A neighboring tissue may have its own measurement between the
            # left and right components of one ventricular measurement.
            active = compact[-1][1] == 0 or (active and original.lstrip().startswith(("邻近", "邻接")))
        elif active and VENTRICULAR_SHAPE.fullmatch(original):
            value = original
        elif active and SIDE_DEGREE.fullmatch(original):
            value = ""
        elif active and INHERITED.match(original):
            value = strip_target(original, continuation=True)
        elif active and (PREFIX.fullmatch(original[:QUANTITY.search(original).start()]) if QUANTITY.search(original)
                         else BARE_DEGREE.fullmatch(original)):
            candidate = strip_target(original, continuation=True)
            value = "" if MISSING.fullmatch(candidate) or BARE_DEGREE.fullmatch(candidate) else candidate
        else:
            value = original
            active = False
        if compact and compact[0][1] == 0 and first:
            prefix = DEGREE_BEFORE.sub("", original[:first])
            prefix = re.sub(rf"{DEGREE}(?=(?:双侧|两侧|左侧|右侧)?\s*$)", "", prefix)
            value = prefix + value[first:]
        if value != original:
            changed[index] = value
            if not value.strip() and index:
                changed[index - 1] = ""
        if index + 1 < len(parts) and parts[index + 1] in ("。", "；", ";", "\n"):
            active = False
    return "".join(changed)
