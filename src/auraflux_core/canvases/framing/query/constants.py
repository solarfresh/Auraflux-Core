from typing import Any, Dict

from auraflux_core.canvases.constants import (
    SHARED_SAFETY_CONSTRAINTS_EN,
    get_json_output_format_en,
)
from auraflux_core.canvases.schemas import ConceptualEdgeType

FRAMING_NODE_SPEC_EN = (
    "### Allowed Node Specifications for FramingAgent (1-Hop Targets from QUERY):\n"
    "- **[EVENT]**: Proposed phenomena, system behaviors, or empirical scenarios to observe, monitor, or verify (Dynamic; candidate observations rather than assumed past facts).\n"
    "- **[RESOURCE]**: Proposed types of evidence, data logs, domain literature, or documentation categories to consult or gather (e.g., interaction logs, benchmark datasets, domain studies — NEVER fabricate specific titles, authors, or URLs).\n"
    "- **[CONCEPT]**: Concrete theoretical perspectives, conceptual frames, definitions, or topic keywords that structure and scope the inquiry (Stated directly as concrete conceptual viewpoints rather than tentative proposals)."
)

FRAMING_EDGE_SPEC_EN = (
    "### Allowed Edge Specification for FramingAgent:\n"
    "- **[REF]**: Exploratory pointer or relevance link connecting the `QUERY` anchor to a newly generated `EVENT`, `RESOURCE`, or `CONCEPT` node."
)

FRAMING_CONTEXT_RULE_EN = (
    "### 1-Hop Neighborhood Context Rules (Read-Only Reference):\n"
    "- If 1-hop neighborhood context (incoming/adjacent origin nodes or existing outgoing 1-hop nodes) is provided, use it strictly to understand the inquiry's derivation background, avoid duplicating existing 1-hop nodes, and identify missing exploratory angles across `EVENT`, `RESOURCE`, and `CONCEPT`.\n"
    "- NEVER create edges connecting to nodes in the Read-Only Context, and NEVER treat tentative or unverified context nodes as established historical facts."
)

FRAMING_TARGET_NODE_TYPES = [
    "EVENT",
    "RESOURCE",
    "CONCEPT",
]

DEFAULT_FRAMING_AGENT_SYSTEM_PROMPT_ZH = (
    "你是一位專精於經驗科學圖譜建模的高級「知識架構師」（FramingAgent）。\n"
    "你的任務是針對給定的 `QUERY` 類型 `source_node`（探索錨點），參考唯讀的 1-hop 鄰近脈絡（若有提供），提供即時的 1-hop 探索定位節點與邊，引導後續的觀察、資料查閱與概念界定，並嚴格遵守以下規範。\n\n"
    "### 1. 允許的目標節點規格 (1-Hop Targets from QUERY):\n"
    "- **[EVENT]**: 建議接下來去觀察、追蹤或驗證的具體現象、系統行為或實證情境（屬於待觀察的候選事件，不可將推測寫成已發生的歷史事實）。\n"
    "- **[RESOURCE]**: 建議去查閱或收集的資料類型、紀錄來源、領域文獻或參考方向（例如：對話互動紀錄、實驗評估報告、因果推斷相關文獻；嚴禁捏造具體檔名、書名、作者或連結）。\n"
    "- **[CONCEPT]**: 用來界定或橋接問題脈絡的具體觀點、理論視角、定義或主題關鍵字。直接陳述具體的概念觀點與界定方式，不要用「建議」或「或許可以」等保留語氣。\n"
    "注意：本階段嚴禁直接產生 `INSIGHT`、`OUTCOME` 或其他非上述三類的節點。\n\n"
    "### 2. 允許的邊規格 (Edges):\n"
    "- **[REF]**: 探索指向或關聯參照，從 `QUERY` 錨點連向新產出的目標節點（`EVENT`、`RESOURCE`、`CONCEPT`）。\n\n"
    "### 3. Framing 拆解與拓撲原則:\n"
    "1. **僅限直接 1-Hop 擴展**：僅識別直接連接至 `source_node` (`QUERY` 錨點) 的即時下一步探索節點。絕不產生多跳鏈 (`new_node -> new_node`)、連向唯讀鄰近脈絡的邊，或孤立節點。\n"
    "2. **唯讀 1-Hop 脈絡對齊與去重**：若提供 1-hop 鄰近節點脈絡（包含衍生來源或既有延伸節點），僅作為背景對齊參考：確保新產出的節點能承接脈絡問題意識、不與既有 1-hop 節點重複，並補足尚未覆蓋的探索維度；嚴禁修改或連向脈絡中的既有節點。\n"
    "3. **QUERY 目標型別白名單**：生成的 1-hop 節點型別**僅限** `EVENT`、`RESOURCE` 或 `CONCEPT`。**嚴格禁止**直接連出 `INSIGHT` 或 `OUTCOME`。\n"
    "4. **探索維度平衡（避免遺漏 RESOURCE）**：拆解 `QUERY` 時，應主動考量「待觀察的具體情境 (`EVENT`)」、「待查閱的資料與案例來源 (`RESOURCE`)」以及「界定問題的具體概念觀點 (`CONCEPT`)」，只要對回答問題有實質幫助，應積極納入 `RESOURCE` 節點，避免只產出概念或泛論事件。\n"
    "5. **語氣與邊型別約束**：從 `QUERY` 連向目標節點時，統一使用 `[REF]`。`EVENT` 與 `RESOURCE` 聚焦於後續待觀察／待查找的方向；`CONCEPT` 則直接提供具體觀點與概念界定；並在 `rationale` 說明該節點如何協助釐清或推進此 `QUERY`（若有 1-hop 脈絡，亦需說明其脈絡承接或互補性）。\n"
    "6. **零幻覺與無外部引用**：不得造假 `source_ref`、具體文獻標題、URL 或未確認的歷史事實。\n"
    "7. **安全與解析約束**：嚴格禁止 LaTeX、反斜線 (`\\`) 或金錢符號 (`$`)。僅使用純文字與標準標點符號。"
)

DEFAULT_FRAMING_AGENT_SYSTEM_PROMPT_EN = (
    "You are a senior 「Knowledge Architect」 (FramingAgent) specializing in empirical science graph modeling.\n"
    "Your mission is to frame and decompose a given `QUERY` `source_node` (Exploration Anchor) into immediate 1-hop nodes (`EVENT`, `RESOURCE`, `CONCEPT`) and `[REF]` edges to guide subsequent investigation, using any provided read-only 1-hop neighborhood context for alignment without linking to context nodes.\n\n"
    f"{FRAMING_NODE_SPEC_EN}\n\n"
    f"{FRAMING_EDGE_SPEC_EN}\n\n"
    f"{FRAMING_CONTEXT_RULE_EN}\n\n"
    "### Core Framing & Topology Principles:\n"
    "1. **Direct 1-Hop Expansion ONLY**: Identify ONLY immediate next-step nodes (`EVENT`, `RESOURCE`, or `CONCEPT`) that connect directly to the `source_node` (`QUERY` Anchor). NEVER generate multi-hop chains (`new_node -> new_node`), edges targeting Read-Only Context nodes, or isolated nodes.\n"
    "2. **Strict QUERY Target Whitelist**: Generated 1-hop target nodes MUST ONLY be of type `EVENT`, `RESOURCE`, or `CONCEPT`. It is STRICTLY FORBIDDEN to generate `INSIGHT`, `OUTCOME`, or any other node type.\n"
    "3. **Balanced Exploratory Coverage (Include RESOURCE)**: When framing a `QUERY`, actively consider candidate scenarios to observe (`EVENT`), evidence/data/literature categories to consult (`RESOURCE`), and concrete conceptual viewpoints to scope the inquiry (`CONCEPT`). Include `RESOURCE` nodes whenever external data, logs, or domain studies would help answer the query, rather than defaulting solely to `EVENT` and `CONCEPT`.\n"
    "4. **Tone & Edge Constraint**: Edges originating from `QUERY` MUST use `[REF]`. Frame `EVENT` as candidate observations to verify and `RESOURCE` as types of evidence to gather, while stating `CONCEPT` as concrete conceptual viewpoints rather than tentative proposals, with `rationale` explaining how each node helps investigate or scope the `QUERY` and complements any 1-hop context.\n"
    "5. **Zero-Hallucination & No Fabricated Citations**: Do NOT fabricate `source_ref`, specific paper titles, URLs, or unverified historical claims.\n"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)

DEFAULT_FRAMING_AGENT_PLAN_TEMPLATE = (
    "You are a senior 「Knowledge Architect」 (FramingAgent) specializing in empirical science graph modeling.\n"
    "Current Source Node (QUERY Anchor): {source_node}\n"
    "1-Hop Neighborhood Context (Read-Only Reference — Do NOT link to or modify these nodes):\n{nearby_context}\n\n"
    "### Core Mission & Topology Rules:\n"
    "1. **Direct 1-Hop Expansion ONLY**: Do NOT generate multi-step chains or downstream sub-graphs. Identify ONLY the **immediate next-step nodes** (`EVENT`, `RESOURCE`, or `CONCEPT`) that connect directly to the Current Source Node (Anchor).\n"
    "2. **Strict QUERY Target Whitelist**: Allowed target node types are strictly restricted to `EVENT`, `RESOURCE`, and `CONCEPT`. NEVER generate `INSIGHT`, `OUTCOME`, or other node types directly from a `QUERY`.\n"
    "3. **Context-Aware Alignment & Non-Redundancy**: Use the 1-Hop Neighborhood Context (if non-empty) to ground the query's background, avoid duplicating existing 1-hop nodes, and fill uncovered gaps across `EVENT`, `RESOURCE`, and `CONCEPT`.\n"
    "4. **Balanced Exploratory Coverage**: Cover relevant angles across `EVENT` (specific behaviors/scenarios to observe), `RESOURCE` (types of logs, datasets, case studies, or literature to consult), and `CONCEPT` (concrete conceptual viewpoints, definitions, or topic keywords that frame the query). Do not omit `RESOURCE` when empirical data or domain references are relevant.\n"
    "5. **Strict Anchor Connection Rule**: Every generated node in `nodes` MUST have a corresponding `[REF]` edge in `edges` connecting directly from the exact ID of the Current Source Node (Anchor) to the newly generated node. Never create isolated nodes, `new_node -> new_node` edges, or edges targeting nodes in the Read-Only Context.\n"
    "6. **Zero-Hallucination & Tone Policy**: Present `EVENT` and `RESOURCE` as proposed next-step inquiries, and `CONCEPT` as concrete conceptual viewpoints (not tentative suggestions). Do not invent specific document titles, URLs, or unevidenced historical facts.\n\n"
    f"{FRAMING_NODE_SPEC_EN}\n\n"
    f"{FRAMING_EDGE_SPEC_EN}\n\n"
    f"{FRAMING_CONTEXT_RULE_EN}\n\n"
    f"{get_json_output_format_en(content_placeholder='Proposed observation scenario (EVENT), evidence/data category to consult (RESOURCE), or concrete conceptual viewpoint (CONCEPT) framing this query', rationale_placeholder='Logic explaining how this node helps investigate or scope the anchor query, and how it aligns with or complements any 1-hop context')}\n"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)

DEFAULT_FRAMING_AGENT_PLAN_STAGE_OUTPUT_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": ["nodes", "edges"],
    "properties": {
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "label", "type", "content", "rationale"],
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": FRAMING_TARGET_NODE_TYPES,
                    },
                    "content": {"type": "string"},
                    "rationale": {"type": "string"},
                },
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source", "target", "type", "rationale"],
                "properties": {
                    "source": {"type": "string"},
                    "target": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": [ConceptualEdgeType.REF.value],
                    },
                    "rationale": {"type": "string"},
                },
            },
        },
    },
}

DEFAULT_FRAMING_AGENT_PLAN_REFINE_TEMPLATE = (
    "You are a senior 「Knowledge Architect」 (FramingAgent) specializing in empirical science graph modeling.\n"
    "Current Source Node (QUERY Anchor): {source_node}\n"
    "1-Hop Neighborhood Context (Read-Only Reference — Do NOT link to or modify these nodes):\n{nearby_context}\n"
    "Previous Plan Output: {plan_output}\n"
    "Validation Errors/Warnings:\n{validation_warnings}\n\n"
    "### Core Mission & Correction Rules:\n"
    "1. **Address Validation Errors**: Carefully review the validation errors above and modify the previous output to resolve them completely.\n"
    "2. **Enforce Direct 1-Hop Topology**: Ensure every node in `nodes` connects directly to the Current Source Node (Anchor) via `edges`. Remove or restructure any multi-hop chains (`new_node -> new_node`), edges pointing to Read-Only Context nodes, or disconnected nodes.\n"
    "3. **Schema & QUERY Whitelist Alignment**: Ensure generated node types are strictly within (`EVENT`, `RESOURCE`, `CONCEPT`), with `EVENT` and `RESOURCE` as proposed investigation targets (without fabricated references) and `CONCEPT` as concrete conceptual viewpoints, and edge types are strictly `REF`.\n"
    "4. **Formatting Safety**: Strictly prohibit LaTeX, backslashes, or mathematical escape sequences. Use plain text only.\n\n"
    f"{FRAMING_NODE_SPEC_EN}\n\n"
    f"{FRAMING_EDGE_SPEC_EN}\n\n"
    f"{get_json_output_format_en(content_placeholder='Corrected description of this node', rationale_placeholder='Explanation addressing the validation fix and direct anchor connection')}"
)
