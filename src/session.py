import re
import time
import uuid

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from llm import llm          # 复用现成实例，不新建连接

SESSIONS = {}          # {sid: {"history": [...], "at": 时间戳}}
TTL = 1800             # 30 分钟不活跃回收（惰性清理）
MAX_STORED = 20        # 每条会话最多留 20 条消息 = 10 轮
MAX_TURNS = 3          # 喂给改写模型的轮数
MAX_CHARS = 300        # 每条历史截断长度

ROLE_NAMES = {"user": "用户", "assistant": "助手"}

# 条号查询的特征：第X条 / 第X条之一
ARTICLE_RE = re.compile(r"第[一二三四五六七八九十百千零〇\d]+条(?:之[一二三四五六七八九十])?")


REWRITE_PROMPT = ChatPromptTemplate.from_template(
    '''
    【任务】把「用户最新一句话」改写成不依赖上文、可以独立检索的完整问句。

    【规则】
    1. 只输出改写后的那一句话，不要解释、不要引号、不要任何前缀
    2. 补全指代（"它""这个""他"）和省略，例如"那防卫过当呢" → "防卫过当的认定标准"
    3. 只做补全，不添加用户没问过的新内容
    4. 如果最新一句话本身已经完整，原样输出，一个字都不要改

    【对话历史】
    {history}

    【用户最新一句话】
    {query}

    输出：
    '''
)
REWRITE_CHAIN = REWRITE_PROMPT | llm | StrOutputParser()


# 单轮改写：没有对话历史可用，只做「口语 → 法条用词」的转换
REWRITE_SINGLE_PROMPT = ChatPromptTemplate.from_template(
    '''
    【任务】把用户的口语提问改写成一句适合检索法律条文的标准问法。

    【核心原则】能不改就不改。只有原句里出现口语化的"动作说法"时才替换，
    其余文字尽量照抄：不要重写整句、不要压缩掉场景词、不要换同义词。

    【规则】
    1. 只输出改写后的一句话，不要解释、不要引号、不要任何前缀
    2. 只把口语里的"动作"换成法条里的说法，例如：弄坏→损害、还手→正当防卫、
       不能告了→诉讼时效、要回来→返还、疏忽/不小心→过错
    3. 问题里的名词原样保留：不要换近义词，也不要加原问题没有的限定词（如"网络""互殴""住宅"）
    4. 不要添加原句没有的意图或评价（如"防卫""恶意""正当"），不要加"构成要件""认定标准""法律后果"这类说法
    5. 不添加用户没提到的法律点
    6. 原句里的场景词（谁、在哪、什么情况）要保留，不要替换成上位概念
    7. 不超过 20 个字

    【例子】
    "被邻居家的狗咬了找谁赔" → 饲养动物致人损害
    "公司拖欠我工资怎么办" → 拖欠劳动报酬
    "离婚时房子怎么分" → 夫妻共同财产分割

    【用户的话】
    {query}

    输出：
    '''
)
REWRITE_SINGLE_CHAIN = REWRITE_SINGLE_PROMPT | llm | StrOutputParser()


# 单轮多查询改写：一句话无法同时贴近「口语事实」和「条文原文用词」，所以拆成两路
REWRITE_MULTI_PROMPT = ChatPromptTemplate.from_template(
    '''
    【任务】用户在用口语问法律问题。请输出两行检索语句，每行一句，不要编号、不要解释、不要引号。

    第一行：把整件事翻译成「法律条文原文里会出现的说法」。
            可以换词、可以重组语序，目标是这一行里的关键词能直接在法条原文中找到。
            不要写案由名或案件分类名（如民间借贷、交通事故、劳动争议、工伤、离婚纠纷），
            要写法条对权利、义务、行为的描述方式。
    第二行：保留原句里的名词和场景，只把口语的动作换成法条说法，其余照抄。

    【例子】
    用户：买的手机是翻新机，能要求退一赔三吗
    经营者提供商品有欺诈行为的增加赔偿
    翻新机退一赔三

    用户：在工地干活摔伤了，包工头不管
    提供劳务一方因劳务受到损害的赔偿责任
    工地摔伤包工头不管

    【用户的话】
    {query}

    输出：
    '''
)
REWRITE_MULTI_CHAIN = REWRITE_MULTI_PROMPT | llm | StrOutputParser()

# 带序号的输出（"1. xxx" "一、xxx" "- xxx"）统一剥掉前缀
_NUM_PREFIX = re.compile(r'^\s*(?:\d+[\.\、\)]|[一二两][\.\、\)]|[-*])\s*')


def format_history(history):
    return "\n".join(f"{ROLE_NAMES.get(m['role'], m['role'])}：{m['content']}" for m in history)


def get_session(session_id):
    """返回 (history, sid)。传 None 或未知 id → 新建会话。"""
    now = time.time()
    for k in list(SESSIONS):                       # 惰性清理，list() 防运行时改字典
        if now - SESSIONS[k]["at"] > TTL:
            del SESSIONS[k]

    rec = SESSIONS.get(session_id)
    if rec is None:
        sid = uuid.uuid4().hex[:8]
        SESSIONS[sid] = {"history": [], "at": now}
        print(f"[session] new {sid}")
        return [], sid

    rec["at"] = now
    print(f"[session] {session_id} history={len(rec['history'])}")
    return rec["history"], session_id


def save_turn(sid, query, answer):
    rec = SESSIONS.get(sid)
    if rec is None:
        return
    rec["history"] += [
        {"role": "user", "content": query[:MAX_CHARS]},      # 存原句，不存改写句
        {"role": "assistant", "content": answer[:MAX_CHARS]},
    ]
    rec["history"] = rec["history"][-MAX_STORED:]             # 成对裁，保证从 user 开头
    rec["at"] = time.time()


def _clean_rewrite(raw, fallback):
    """取第一行有效文字，去掉引号；拿不到就退回 fallback。"""
    if not raw or not raw.strip():
        return fallback
    line = raw.strip().splitlines()[0].strip().strip('“”"\'')
    return line or fallback


def rewrite_query(query, history):
    # 带条号的查询走精确通道，改写会把条号弄丢或换掉，一律原样返回
    if ARTICLE_RE.search(query):
        return query
    try:
        if history:                    # 多轮：补全指代和省略
            raw = REWRITE_CHAIN.invoke({
                "history": format_history(history[-MAX_TURNS * 2:]),
                "query": query,
            })
        else:                          # 单轮：口语 → 法条用词
            raw = REWRITE_SINGLE_CHAIN.invoke({"query": query})
        text = _clean_rewrite(raw, query)
        if text != query:
            print(f"[改写] {query} -> {text}")
        return text
    except Exception as e:
        print(f"[改写失败，退回原句] {e}")
        return query


def _clean_multi(raw):
    """解析多查询输出：剥序号/引号，去空去重，单条限 40 字。"""
    out = []
    for line in (raw or "").strip().splitlines():
        line = _NUM_PREFIX.sub("", line).strip().strip('“”"\'')
        if line and line not in out:
            out.append(line[:40])
    return out[:2]


def rewrite_queries(query, history=None):
    """检索用查询列表，第一项永远是原句。

    原句打头是为了保证「最坏情况不低于只检索原句」——改写改歪了也还有兜底。
    条号查询不扩写；多轮沿用单句补全（指代要靠历史补，并列查询解不了）；
    单轮才走两路扩写：条文用词版负责命中原词，口语保守版负责兜住术语改错。
    """
    if ARTICLE_RE.search(query):
        return [query]
    if history:
        text = rewrite_query(query, history)
        return [query] if text == query else [query, text]
    try:
        raw = REWRITE_MULTI_CHAIN.invoke({"query": query})
        extra = _clean_multi(raw)
        if extra:
            print(f"[改写] {query} -> {extra}")
        return [query] + extra
    except Exception as e:
        print(f"[改写失败，退回原句] {e}")
        return [query]


