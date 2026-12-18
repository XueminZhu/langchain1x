"""单元十合并篇（61–64）：SQL agent 与数据分析。

全部实验在本机 sqlite + DeepSeek 上真跑，不依赖额外 key、不伪造生成器数字。
五组实验对应规划里的五个知识点：
  1. 一句自然语言怎么变成真 SQL：模型只写字符串，执行权在我们手里
  2. 表结构塞进 system prompt vs 用工具按需取：请求体大小与选表差异
  3. DELETE 之前那道确认闸：HumanInTheLoopMiddleware 的 approve/edit/reject
  4. SQL 写错：ToolErrorMiddleware 把报错回喂给模型，它自己改 SQL 再来
  5. 数据分析：agent 写一段受限 Python 算同比环比，把结论落成文件

取证走官方双通道（articles/_shared/common.py）：
  wrap_model_call 抓「组装后交给模型的最终消息、工具列表、模型返回的 tool_calls」；
  BaseTracer 抓每次 LLM 调用的 token_usage。
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (HumanInTheLoopMiddleware,
                                         ToolErrorMiddleware)
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from articles._shared.common import TraceModelCalls, make_model  # noqa: E402

TRACER = TraceModelCalls(label="unit10 sql agent / data analysis")

# ---------------------------------------------------------------- 真实数据
CONN = sqlite3.connect(":memory:", check_same_thread=False)
CONN.row_factory = sqlite3.Row
CONN.executescript(
    """
    CREATE TABLE orders (
        order_id INTEGER PRIMARY KEY, region TEXT, amount REAL,
        order_date TEXT, status TEXT, customer_id INTEGER, product TEXT
    );
    CREATE TABLE orders_archive (
        order_id INTEGER, area TEXT, amount REAL, order_date TEXT
    );
    CREATE TABLE customers (
        customer_id INTEGER PRIMARY KEY, name TEXT, tier TEXT
    );
    """
)
_ROWS = [
    (1, "华东", 12800.0, "2025-11-06", "已完成", 101, "标准版"),
    (2, "华东", 9600.0, "2026-10-12", "已完成", 102, "专业版"),
    (3, "华东", 21400.0, "2026-11-03", "已完成", 101, "专业版"),
    (4, "华东", 7300.0, "2026-11-21", "已完成", 103, "标准版"),
    (5, "华南", 15200.0, "2025-11-18", "已完成", 104, "专业版"),
    (6, "华南", 8800.0, "2026-10-25", "已完成", 105, "标准版"),
    (7, "华南", 11900.0, "2026-11-09", "已完成", 104, "专业版"),
    (8, "华南", 6400.0, "2026-11-27", "待发货", 106, "标准版"),
    (9, "华北", 5100.0, "2025-11-22", "已完成", 107, "标准版"),
    (10, "华北", 9700.0, "2026-10-08", "已完成", 108, "专业版"),
    (11, "华北", 18300.0, "2026-11-14", "已完成", 107, "专业版"),
    (12, "华北", 4200.0, "2026-11-29", "已完成", 109, "标准版"),
]
CONN.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", _ROWS)
CONN.executemany(
    "INSERT INTO orders_archive VALUES (?,?,?,?)",
    [(901, "华东", 3000.0, "2023-05-01"), (902, "华南", 2500.0, "2024-01-08"),
     (903, "华东", 1800.0, "2026-09-02")],
)
CONN.executemany(
    "INSERT INTO customers VALUES (?,?,?)",
    [(101, "甲公司", "A"), (102, "乙公司", "B"), (103, "丙公司", "B"),
     (104, "丁公司", "A"), (105, "戊公司", "C"), (106, "己公司", "C"),
     (107, "庚公司", "A"), (108, "辛公司", "B"), (109, "壬公司", "C")],
)
CONN.commit()

SCHEMA_DDL = """CREATE TABLE orders (order_id INTEGER, region TEXT, amount REAL,
    order_date TEXT, status TEXT, customer_id INTEGER, product TEXT);
CREATE TABLE orders_archive (order_id INTEGER, area TEXT, amount REAL, order_date TEXT);
CREATE TABLE customers (customer_id INTEGER, name TEXT, tier TEXT);"""

BASE_SYS = "你是订单数据分析助手。只根据工具返回的真实数据回答，不编造数字。"


def hr(title: str) -> None:
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")


def sql_rows(sql: str):
    cur = CONN.execute(sql)
    return [dict(r) for r in cur.fetchall()]


# ---------------------------------------------------------------- 工具
@tool
def run_sql(sql: str) -> str:
    """执行只读 SQL 查询，返回 JSON 结果行。只允许 SELECT。"""
    if not sql.strip().upper().startswith("SELECT"):
        raise ValueError("只允许 SELECT 查询，写操作请用审核通道")
    try:
        rows = sql_rows(sql)
    except sqlite3.Error as e:
        raise ValueError(f"SQL 执行失败: {e}") from e
    print(f"  [run_sql] {sql}")
    print(f"  [run_sql] 返回 {len(rows)} 行: {json.dumps(rows[:4], ensure_ascii=False)}")
    return json.dumps(rows, ensure_ascii=False)


@tool
def list_tables() -> str:
    """按需取数据库里有哪些表，以及每张表的建表语句。"""
    rows = sql_rows("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name")
    return json.dumps(rows, ensure_ascii=False)


@tool
def execute_change(sql: str) -> str:
    """执行一条会改动数据的 SQL（DELETE / UPDATE），返回受影响行数。"""
    cur = CONN.execute(sql)
    CONN.commit()
    affected = cur.rowcount
    print(f"  [execute_change] 已执行: {sql} | 影响 {affected} 行")
    return f"EXECUTED: {sql} 影响行数={affected}"


@tool
def run_python(code: str) -> str:
    """在受限执行器里跑一段 Python，把 rows 变量加工成指标并写 result 变量。
    可用内置：sum/len/sorted/round/min/max/str/int/float/list/dict/range/enumerate/zip。
    结果会落成 analysis_result.json。"""
    builtins = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
    blocked = {"__import__", "open", "eval", "exec", "compile", "input", "exit", "quit"}
    safe = {k: v for k, v in builtins.items() if k not in blocked}
    scope = {"__builtins__": safe, "rows": ROWS_FOR_PYTHON, "result": None}
    exec(code, scope, scope)  # noqa: S102 - 受限执行器，非沙箱，仅本机演示
    result = scope.get("result")
    (HERE / "analysis_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [run_python] 写入 analysis_result.json: {json.dumps(result, ensure_ascii=False)[:200]}")
    return json.dumps(result, ensure_ascii=False)


ROWS_FOR_PYTHON: list[dict] = []


# ---------------------------------------------------------------- 实验一
def exp1_nl_to_sql() -> dict:
    hr("实验一：一句自然语言怎么变成真 SQL")
    agent = create_agent(
        model=make_model(), tools=[run_sql], system_prompt=BASE_SYS + " 表 orders 的列："
        "order_id, region, amount, order_date, status, customer_id, product。",
        middleware=[TRACER.as_middleware()],
    )
    cfg = {"callbacks": [TRACER.as_callback()]}
    out = agent.invoke(
        {"messages": [HumanMessage(content="2026 年 11 月华东地区的销售总额是多少？")]},
        config=cfg,
    )
    calls = [tc for e in TRACER.rounds for tc in e["received"]["tool_calls"]
             if tc["name"] == "run_sql"]
    answer = str(out["messages"][-1].content)
    print(f"模型生成的 SQL : {calls[0]['args']['sql'] if calls else 'N/A'}")
    print(f"真实执行结果   : {sql_rows('SELECT SUM(amount) AS total FROM orders WHERE region=' + chr(39) + '华东' + chr(39) + ' AND order_date LIKE ' + chr(39) + '2026-11%' + chr(39))}")
    print(f"最终回答       : {answer[:160]}")
    print("关键：模型只负责写 SQL 字符串，执行与权限始终在我们手里。")
    return {"model_sql": calls[0]["args"]["sql"] if calls else None,
            "answer": answer[:200], "tool_calls": len(calls)}


# ---------------------------------------------------------------- 实验二
def exp2_schema_channel() -> dict:
    hr("实验二：表结构塞进提示词，还是让工具按需去取")
    question = "统计 2026 年 11 月各地区的订单总额，按总额从高到低排列"
    results = {}
    # A：schema 全塞进 system prompt
    before = len(TRACER.rounds)
    agent_a = create_agent(
        model=make_model(), tools=[run_sql],
        system_prompt=BASE_SYS + "\n表结构：\n" + SCHEMA_DDL,
        middleware=[TRACER.as_middleware()],
    )
    out_a = agent_a.invoke({"messages": [HumanMessage(content=question)]},
                           config={"callbacks": [TRACER.as_callback()]})
    ra = TRACER.rounds[before]
    sql_a = next((tc["args"]["sql"] for e in TRACER.rounds[before:]
                  for tc in e["received"]["tool_calls"] if tc["name"] == "run_sql"), "")
    print(f"[A 全量注入] system_prompt 字符数: {len(ra['sent']['system_prompt'] or '')}")
    print(f"[A 全量注入] 工具列表: {[t['name'] for t in ra['sent']['tools']]}")
    print(f"[A 全量注入] 模型写的 SQL: {sql_a}")
    print(f"[A 全量注入] 回答: {str(out_a['messages'][-1].content)[:120]}")

    # B：schema 不进提示词，给 list_tables 工具按需取
    before = len(TRACER.rounds)
    agent_b = create_agent(
        model=make_model(), tools=[list_tables, run_sql],
        system_prompt=BASE_SYS + " 需要表结构时先调用 list_tables。",
        middleware=[TRACER.as_middleware()],
    )
    out_b = agent_b.invoke({"messages": [HumanMessage(content=question)]},
                           config={"callbacks": [TRACER.as_callback()]})
    rb = TRACER.rounds[before]
    calls_b = [tc for e in TRACER.rounds[before:]
               for tc in e["received"]["tool_calls"]]
    sql_b = next((tc["args"]["sql"] for tc in calls_b if tc["name"] == "run_sql"), "")
    used_schema_tool = any(tc["name"] == "list_tables" for tc in calls_b)
    print(f"[B 按需取] system_prompt 字符数: {len(rb['sent']['system_prompt'] or '')}")
    print(f"[B 按需取] 工具列表: {[t['name'] for t in rb['sent']['tools']]}")
    print(f"[B 按需取] 是否先调用 list_tables: {used_schema_tool}")
    print(f"[B 按需取] 模型写的 SQL: {sql_b}")
    print(f"[B 按需取] 回答: {str(out_b['messages'][-1].content)[:120]}")
    print("关键：SQL 写得对不对，先看模型有没有看清表结构；按需取把结构成本挪到了需要的那一轮。")
    results = {
        "a_prompt_chars": len(ra["sent"]["system_prompt"] or ""),
        "a_tools": [t["name"] for t in ra["sent"]["tools"]],
        "a_sql": sql_a,
        "b_prompt_chars": len(rb["sent"]["system_prompt"] or ""),
        "b_tools": [t["name"] for t in rb["sent"]["tools"]],
        "b_used_list_tables": used_schema_tool,
        "b_sql": sql_b,
        "b_rounds": len(TRACER.rounds) - before,
    }
    return results


# ---------------------------------------------------------------- 实验三
def exp3_hitl_gate() -> dict:
    hr("实验三：DELETE 之前那道确认闸，approve / edit / reject 三种决策")
    mw = HumanInTheLoopMiddleware(
        interrupt_on={"execute_change": {"allowed_decisions": ["approve", "edit", "reject"]}}
    )
    agent = create_agent(
        model=make_model(), tools=[list_tables, execute_change], checkpointer=InMemorySaver(),
        system_prompt=BASE_SYS + " 表 orders_archive 的列：order_id, area, amount, order_date。"
        "需要删除数据时直接调用 execute_change，用 order_date 判断年份，不要反问。",
        middleware=[mw, TRACER.as_middleware()],
    )
    question = "把 orders_archive 表里 2024 年之前的记录删掉"
    outcomes = {}
    for decision, thread in [("approve", "u10-approve"), ("edit", "u10-edit"),
                             ("reject", "u10-reject")]:
        # 每个 thread 从同一份归档数据出发，避免前一个决策改了库影响后一个
        CONN.execute("DELETE FROM orders_archive")
        CONN.executemany(
            "INSERT INTO orders_archive VALUES (?,?,?,?)",
            [(901, "华东", 3000.0, "2023-05-01"), (902, "华南", 2500.0, "2024-01-08"),
             (903, "华东", 1800.0, "2026-09-02")],
        )
        CONN.commit()
        cfg = {"configurable": {"thread_id": thread},
               "callbacks": [TRACER.as_callback()]}
        out1 = agent.invoke({"messages": [HumanMessage(content=question)]}, config=cfg)
        irq = out1.get("__interrupt__", [None])[0]
        req = irq.value.get("action_requests", []) if irq is not None else []
        print(f"[{decision}] invoke 停在闸前，字段: {list(out1.keys())}")
        print(f"[{decision}] 待批动作: {req}")
        if decision == "edit":
            resume = {"decisions": [{"type": "edit",
                                     "edited_action": {"name": "execute_change",
                                                       "args": {"sql": "DELETE FROM orders_archive WHERE order_date < '2023-01-01'"}}}]}
        elif decision == "reject":
            resume = {"decisions": [{"type": "reject", "message": "归档数据不许动"}]}
        else:
            resume = {"decisions": [{"type": "approve"}]}
        out2 = agent.invoke(Command(resume=resume), config=cfg)
        executed_msgs = [str(getattr(m, "content", "")) for m in out2["messages"]
                         if "EXECUTED:" in str(getattr(m, "content", ""))]
        print(f"[{decision}] 工具是否真的执行: {bool(executed_msgs)}")
        print(f"[{decision}] 实际执行的 SQL: {executed_msgs[0] if executed_msgs else '（未执行）'}")
        print(f"[{decision}] 终答: {str(out2['messages'][-1].content)[:110]}")
        outcomes[decision] = {"action_requests": req,
                              "tool_executed": bool(executed_msgs),
                              "executed_sql": executed_msgs[0] if executed_msgs else None,
                              "answer": str(out2["messages"][-1].content)[:160]}
    print("关键：危险 SQL 不是靠提示词劝阻，是在执行前插一道闸，决策权交回给人。")
    return outcomes


# ---------------------------------------------------------------- 实验四
def exp4_error_feedback() -> dict:
    hr("实验四：SQL 写错，把报错喂回去让它自己改")

    def sql_error_to_model(e: Exception, request) -> str:
        return f"SQL 执行失败：{e}。请检查列名后改 SQL 再试一次。"

    agent = create_agent(
        model=make_model(), tools=[run_sql],
        system_prompt=BASE_SYS + " 表 orders 有 region / amount / order_date 列。",
        middleware=[ToolErrorMiddleware(on_error=sql_error_to_model), TRACER.as_middleware()],
    )
    before = len(TRACER.rounds)
    # 故意让模型写错：问题里给一个不存在的列名提示
    out = agent.invoke(
        {"messages": [HumanMessage(content="用 orders 表的 sale_amount 列统计华东总额，若报错请自行修正")]},
        config={"callbacks": [TRACER.as_callback()]},
    )
    calls = [tc for e in TRACER.rounds[before:]
             for tc in e["received"]["tool_calls"] if tc["name"] == "run_sql"]
    errs = [m for m in out["messages"]
            if type(m).__name__ == "ToolMessage" and getattr(m, "status", "") == "error"]
    print(f"模型一共写了几条 SQL: {len(calls)}")
    for i, tc in enumerate(calls, 1):
        print(f"  第 {i} 条: {tc['args']['sql']}")
    print(f"error ToolMessage 条数: {len(errs)}")
    if errs:
        print(f"回给模型的报错: {str(errs[0].content)[:120]}")
    print(f"最终回答: {str(out['messages'][-1].content)[:160]}")
    print("关键：报错变成一条 ToolMessage 回给模型，它会自己改 SQL 再来一次。")
    return {"sql_attempts": [tc["args"]["sql"] for tc in calls],
            "error_messages": [str(m.content)[:160] for m in errs],
            "answer": str(out["messages"][-1].content)[:200]}


# ---------------------------------------------------------------- 实验五
def exp5_data_analysis() -> dict:
    hr("实验五：让 agent 写 Python 算指标，再把结果落成文件")
    global ROWS_FOR_PYTHON
    ROWS_FOR_PYTHON = sql_rows(
        "SELECT substr(order_date,1,7) AS month, region, SUM(amount) AS total "
        "FROM orders GROUP BY month, region ORDER BY month, region")
    print(f"喂给分析器的查询结果: {len(ROWS_FOR_PYTHON)} 行")
    for r in ROWS_FOR_PYTHON:
        print(f"  {r}")
    agent = create_agent(
        model=make_model(), tools=[run_python],
        system_prompt=BASE_SYS + " 已把查询结果放在变量 rows 里（每行有 month/region/total）。"
        "用 run_python 写一段代码，按月份汇总算总额、算相邻月份的环比，"
        "把 dict 结果放进变量 result，键为 month/total/mom。",
        middleware=[TRACER.as_middleware()],
    )
    before = len(TRACER.rounds)
    out = agent.invoke(
        {"messages": [HumanMessage(content="按月份算销售总额和环比，把结果落成文件")]},
        config={"callbacks": [TRACER.as_callback()]},
    )
    code_calls = [tc for e in TRACER.rounds[before:]
                  for tc in e["received"]["tool_calls"] if tc["name"] == "run_python"]
    produced = (HERE / "analysis_result.json")
    data = json.loads(produced.read_text(encoding="utf-8")) if produced.exists() else None
    print(f"模型写的代码: {code_calls[0]['args']['code'][:600] if code_calls else 'N/A'}")
    print(f"产出文件存在: {produced.exists()}")
    print(f"产出文件内容: {json.dumps(data, ensure_ascii=False)[:300]}")
    print(f"最终回答: {str(out['messages'][-1].content)[:160]}")
    print("关键：agent 不止能查数据，还能写脚本把数据加工成结论并落成文件。")
    return {"rows_in": len(ROWS_FOR_PYTHON),
            "code": code_calls[0]["args"]["code"] if code_calls else None,
            "file_exists": produced.exists(), "result": data,
            "answer": str(out["messages"][-1].content)[:200]}


def main() -> None:
    payload = {}
    payload["experiment_1"] = exp1_nl_to_sql()
    payload["experiment_2"] = exp2_schema_channel()
    payload["experiment_3"] = exp3_hitl_gate()
    payload["experiment_4"] = exp4_error_feedback()
    payload["experiment_5"] = exp5_data_analysis()
    payload["trace_rounds"] = TRACER.rounds
    payload["token_usage"] = TRACER.token_tracer.llm_calls
    (HERE / "trace.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    TRACER.print_report()
    print("\n[OK] trace.json 已写入")


if __name__ == "__main__":
    main()
