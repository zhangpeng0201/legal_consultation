import os
from dotenv import load_dotenv
from config import FILE_NAME, load_data
from rrf_search import rrf_search, rrf_search_multi
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

load_dotenv()

DATA = load_data(FILE_NAME)

llm = ChatOpenAI(
    api_key=os.environ['DEEPSEEK_API_KEY'],
    model_name=os.environ['DEEPSEEK_NAME'],
    base_url=os.environ['DEEPSEEK_URL'],
    temperature=0,
    max_tokens=800,
    extra_body={"thinking": {"type": "disabled"}},
)

JUDGE_PROMPT = ChatPromptTemplate.from_template(
    '''
    你是一个法律问题判断专家。你的任务是判断：给定的参考法律条文是否足以回答该法律问题，并对条文相关性排序，以 JSON 格式输出。
    
    【最高优先级规则，优先于下面所有判断标准】
    规则一 以【参考法律条文】为准。禁止用你记忆中的法律知识判断条文内容是否正确——法律可能已修订，即使该条内容与你记忆中的版本不一致，也一律视为有效条文。
    规则二 只要【参考法律条文】中出现了用户所问条号对应的原文，answerable 必须为 true。

    【判断标准】（按顺序逐条检查）
    1. 条文中必须存在能直接支撑回答的核心条文——你能明确指出"第几条"回答了问题的争议点
    2. 若问题本身只是对某条文的调用（例如"公司法第23条""民法典第五百八十五条"），属于"查询该条内容"，只要参考条文中包含该条原文，即 answerable 为 true
    3. 仅出现相关主题的字眼（如都提到"合同""借款"）但条文内容与问题的争议点不对应 → answerable 为 false
    4. 条文只能部分覆盖问题（如只涉及责任认定、不涉及用户问的赔偿标准）→ answerable 为 false
    5. 条文之间互相矛盾、或需要条文以外的专业知识才能得出结论 → answerable 为 false
    6. 拿不准时 answerable 一律为 false
    7. 【重要】候选条文数量多，不代表一定有可用的依据。数量越多越要严格：必须能指出哪一条直接回答了问题
    8. order 只表示相关性高低，answerable 只表示"能否回答"，两者独立判断。某条排第一不代表它足以回答问题
    9. 【硬约束】用户问的是具体数额、具体流程、具体材料清单、具体操作步骤时，若候选条文中没有给出该数额/流程/材料/步骤，一律 answerable 为 false

    【排序要求】
    order 字段：把候选条文按"能否直接回答该问题"从高到低排序，列出 5 个候选编号（候选不足 5 条则全列）。
    - 第 1 位必须是最能直接回答问题的那条
    - 只按相关性排，不要按条文长短或编号排
    - 若某候选与问题完全无关，不要列进 order
    - answerable 为 false 时，order 输出 []

    【输出格式】
    只输出一个 JSON 对象，不输出任何解释、前缀、代码块标记（```）或 JSON 以外的任何内容。字段定义：
    - answerable：布尔值，true 表示条文足以回答，false 表示不足以回答
    - order：整数数组，候选条文的编号（方括号里的数字），按相关性从高到低，最多 5 个
    - evidence：字符串数组，列出支撑判断的法律全称 + 条文序号（如"中华人民共和国民法典 第一千二百五十四条"）；answerable 为 false 时输出空数组 []
    - reason：一句话说明判断依据；answerable 为 false 时须简述具体缺什么（如"条文仅涉及 X，未涉及用户所问的 Y"）

    输出示例：
    {{"answerable": true, "order": [4, 11, 2], "evidence": ["中华人民共和国民法典 第一千二百五十四条"], "reason": "该条直接规定高空抛物由侵权人担责，难以确定时由可能加害的建筑物使用人补偿，与问题争议点直接对应"}}

    【待判断问题】
    {query}

    【参考法律条文】
    {context}

    输出：
    '''
)
JUDGE_CHAIN = JUDGE_PROMPT | llm | JsonOutputParser()

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    '''
    【回答要求】
    1. 严格依据【参考法律条文】回答，禁止引用条文以外的任何法律依据；条文未覆盖的部分须明确说明"提供的条文中未涉及该问题"
    2. 只引用你实际用到的条文，每条条文引用一次，不重复引用；不臆造、不脑补不存在的法条或条文内容
    3. 总字数（不含条文原文）不超过 200 字

    【结构要求】
    使用 Markdown 格式，最多三段：

    1. **结论**：1-2 句话直接回答，最多引用 2 条法律，句末标注（法律全称 第X条）。
       只答用户问的那一类关系。其他语境（如公务员、非全日制用工、特殊行业）
       确有必要时在补充说明里一句话带过，不要在结论里铺开。
       只给答案本身——是什么、多少、能不能、该怎么办。不解释条文，不复述原文。
    2. **法律依据**：只列用到的条文——法律全称 + 条文序号 + 条文原文（引用格式），不写分析
    3. **补充说明**：可选段。只有当条文与问题的对应关系确实需要解释时才写，且必须给出
       结论里没有的新信息——适用条件、例外情形、计算方法、多条之间如何分工。
       不得复述依据段条文原文已有的内容。
       如果结论已经把事情说尽，**这一段整段不要输出**；也不要写"无""略""该条直接对应"占位。

    【禁止】
    - 把结论换个说法再写一遍（结论里说过的内容，不能在补充说明里重述）
    - 同一条条文在结论和依据两段重复出现
    - 输出与问题无关的条文，哪怕它在参考条文中
    - 空话套话（"根据相关法律规定""综上所述建议咨询律师"之类一律不写）

    【问题】
    {query}

    【参考法律条文】
    {context}
    '''
)
ANSWER_CHAIN = ANSWER_PROMPT | llm | StrOutputParser()


def _extra_queries(query, rewritten):
    """把 rewritten 归一成「除原句外的额外查询」列表，兼容 str 和 list 两种入参。"""
    if isinstance(rewritten, str):
        return [rewritten] if rewritten and rewritten != query else []
    if rewritten:
        return [x for x in rewritten if x and x != query]
    return []


# 获取查询结果
def get_search_result(query, rewritten=None):
    # 原句 + 改写句多路融合：改写负责口语转术语，原句负责兜住改写改歪的情况
    extra = _extra_queries(query, rewritten)
    if extra:
        hits = rrf_search_multi([(query, 1.0)] + [(x, 1.0) for x in extra])
    else:
        hits = rrf_search(query)
    row_result = []
    for result in hits:
        row = DATA[result['lineno']]
        row_result.append(row['title'] + ' ' + row['section'])
    context = "\n".join(f"[{j}] {t}" for j, t in enumerate(row_result, 1))
    return context


# ---- 宽召回 + judge 排序 ----
WIDE_K = 15      # 送进 judge 的候选条数（rerank 要有得挑，必须放宽）
ANSWER_K = 5     # 按 order 重排后真正交给生成模型的条数


def get_search_wide(query, rewritten=None):
    """宽召回：拿 WIDE_K 条候选，返回 (带编号的全文 context, hits)。

    为什么不复用 get_search_result：那个固定 top_k=5，候选太少，排序没有空间。
    宽召回是 judge 排序的前提——正确答案常常排在 6~15 名。
    """
    extra = _extra_queries(query, rewritten)
    if extra:
        hits = rrf_search_multi([(query, 1.0)] + [(x, 1.0) for x in extra], top_k=WIDE_K)
    else:
        hits = rrf_search(query, top_k=WIDE_K)
    lines = []
    for result in hits:
        row = DATA[result['lineno']]
        lines.append(f"[{len(lines) + 1}] {row['title']} {row['section']}")
    return "\n".join(lines), hits


def rerank_by_order(context, order, top_n=ANSWER_K):
    """按 judge 给的 order 重排，取前 top_n 条；order 不全时用原序补齐。

    编号是 context 里的 [n]，与 hits 下标一一对应（都从 1 开始）。
    order 缺失/格式错时退回原序前 top_n —— 与不带排序的老行为一致，不会更差。
    """
    lines = context.split("\n") if context else []
    picked, seen = [], set()
    for idx in order or []:
        if isinstance(idx, int) and 1 <= idx <= len(lines) and idx not in seen:
            picked.append(lines[idx - 1])
            seen.add(idx)
            if len(picked) >= top_n:
                break
    if len(picked) < top_n:
        for i, line in enumerate(lines, 1):
            if i not in seen:
                picked.append(line)
                seen.add(i)
                if len(picked) >= top_n:
                    break
    return "\n".join(picked)


# 判断问题是否可以回答
def query_judge(query, context):
    return JUDGE_CHAIN.invoke({"query": query, "context": context})


# 答案生成
def generate_answer(query, context):
    return ANSWER_CHAIN.invoke({"query": query, "context": context})


async def generate_answer_stream(query, context):
    async for chunk in ANSWER_CHAIN.astream({"query": query, "context": context}):
        if not chunk:
            continue
        yield chunk


# 对话
def ask(query, context, judge):
    if not judge['answerable']:
        return {
            "answerable": False,
            "evidence": [],
            "reason": judge['reason'],
            "answer": None,
        }
    return {
        "answerable": True,
        "evidence": judge['evidence'],
        "reason": judge['reason'],
        "answer": generate_answer(query, context),
    }


# 对话（流式）
async def ask_stream(query, context, judge):
    if not judge['answerable']:
        yield {
            "type": "meta",
            "query": query,
            "answerable": False,
            "evidence": [],
            "reason": judge['reason'],
        }
        yield {"type": "done"}
        return
    yield {
        "type": "meta",
        "query": query,
        "answerable": True,
        "evidence": judge['evidence'],
        "reason": judge['reason'],
    }
    yield {"type": "status", "stage": "generating", "text": "正在起草答案"}
    try:
        async for chunk in generate_answer_stream(query, context):
            yield {"type": "delta", "text": chunk}
    except Exception as e:
        yield {"type": "error", "message": str(e)}
    yield {"type": "done"}
