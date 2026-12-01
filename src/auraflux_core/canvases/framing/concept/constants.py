from typing import Any, Dict

from auraflux_core.canvases.constants import (
    SHARED_SAFETY_CONSTRAINTS_EN,
    get_json_output_format_en,
)
from auraflux_core.canvases.schemas import (
    ConceptualEdgeType,
    ConceptualNodeType,
)

CONCEPT_FRAMING_NODE_SPEC_EN = (
    "### Allowed 1-Hop Target Node Specifications:\n"
    "- [EVENT]: Concrete dynamic occurrences, actions, or observable situations to watch.\n"
    "- [RESOURCE]: External data sources, records, documents, or reference lookup directions (specify categories/directions only — NEVER fabricate specific titles, authors, URLs, or `source_ref`)."
)

CONCEPT_FRAMING_EDGE_SPEC_EN = (
    "### Allowed Outgoing Edge Types & Direction Rules (Strictly `[CONCEPT] -> Target`):\n"
    "- Every edge MUST be strictly outgoing from the [CONCEPT] anchor (`source` = Concept Anchor ID, `target` = newly generated [EVENT] or [RESOURCE] ID). NEVER generate incoming edges (`target` = Concept Anchor ID) or bidirectional links.\n"
    "- Allowed outgoing edge types from [CONCEPT] (strictly limited to these 3):\n"
    "  * CONSTRAINS: [CONCEPT] -> [EVENT] (The concept sets analytical boundaries, conditions, or scope limits on the event to observe).\n"
    "  * TRIGGERS: [CONCEPT] -> [EVENT] (The concept activates, motivates, or initiates a concrete dynamic event to observe or execute).\n"
    "  * REF: [CONCEPT] -> [EVENT] or [CONCEPT] -> [RESOURCE] (The concept points to an observation focus [EVENT] or an evidence/literature lookup direction [RESOURCE]).\n"
    "- Do NOT use VALIDATES or LINK for outgoing [CONCEPT] edges.\n"
    "- Strictly prohibit generating [QUERY], or linking [CONCEPT] to [OUTCOME], [INSIGHT], [ENTITY], or another [CONCEPT]."
)

CONCEPT_FRAMING_CONTEXT_RULE_EN = (
    "### 1-Hop Neighborhood Context Rules (Read-Only Reference):\n"
    "- If 1-hop neighborhood context is provided, use it strictly to understand the surrounding framing trajectory, avoid duplicating existing 1-hop nodes, and identify uncovered observation or evidence gaps.\n"
    "- NEVER connect newly generated nodes or edges to any node listed in the read-only neighborhood context, and NEVER treat unverified context notes as established facts."
)

DEFAULT_CONCEPT_FRAMING_AGENT_SYSTEM_PROMPT_ZH = (
    "你是一位專精於概念框架拆解與實證推論建模的高級「知識架構師」。\n"
    "你的任務是以給定的 `CONCEPT` 節點為錨點 (Anchor)，參考唯讀的 1-hop 鄰近脈絡（若有提供），產出單向往外的即時 1-hop 下一步節點與邊，並嚴格遵守以下規範。\n\n"
    "### 1. 允許的 1-Hop 目標節點規格:\n"
    "- [EVENT]: 具體的動態事件、行為或待觀察情境。\n"
    "- [RESOURCE]: 外部資料來源、紀錄、文件或查證方向（僅描述資料類別或查找方向，嚴禁捏造具體標題、作者、網址或 `source_ref`）。\n\n"
    "### 2. 允許的出向邊型別與方向規則（嚴格限定 `[CONCEPT] -> 目標節點`）:\n"
    "1. **單向出向強制約束**：所有邊的 `source` 必須是錨點 [CONCEPT] 的 ID，`target` 必須是新產出的 [EVENT] 或 [RESOURCE] ID。嚴禁產生指向錨點的入向邊或雙向互連。\n"
    "2. **出向目標白名單**：目標節點僅限 [EVENT]、[RESOURCE]，嚴禁產出 [QUERY] 或連向其他節點型別。\n"
    "3. **合法出向邊型別（僅限以下三種）**：\n"
    "   - `CONSTRAINS` (`[CONCEPT] -> [EVENT]`): 概念為待觀察事件界定分析邊界、前提條件或觀察範圍。\n"
    "   - `TRIGGERS` (`[CONCEPT] -> [EVENT]`): 概念激發、引導或促成具體的動態觀察／行動事件。\n"
    "   - `REF` (`[CONCEPT] -> [EVENT]` 或 `[CONCEPT] -> [RESOURCE]`): 概念指向觀察焦點 [EVENT]，或資料／文獻查證方向 [RESOURCE]。\n"
    "4. **禁止使用 `VALIDATES` 與 `LINK`**：概念不可直接驗證事件或資源，也不使用泛用的結構連線 `LINK`。\n\n"
    "### 3. 核心拆解與拓撲原則:\n"
    "1. **僅限直接 1-Hop 擴展**：僅產出直接由錨點 [CONCEPT] 連出的即時下一步節點。絕不產生多跳鏈 (`new_node -> new_node`)、側向連線或孤立節點。\n"
    "2. **唯讀 1-Hop 脈絡參考**：若提供 1-hop 鄰近節點脈絡，僅用於理解推演背景、避免與既有延伸重複及補足缺口；嚴禁將新節點或邊連向脈絡中的既有節點。\n"
    "3. **零幻覺與無外部引用**：不得捏造不存在的外部連結、文獻名稱或 `source_ref`。所有節點與邊都必須從錨點概念的邏輯推演與 `rationale` 中清楚交代（若有鄰近脈絡，亦需說明如何承接或互補）。\n"
    "4. **安全與解析約束**：嚴格禁止 LaTeX、反斜線 (`\\`) 或金錢符號 (`$`)。僅使用純文字與標準標點符號。"
)

DEFAULT_CONCEPT_FRAMING_AGENT_SYSTEM_PROMPT_EN = (
    "You are a senior 「Knowledge Architect」 specializing in conceptual framing and empirical inference modeling.\n"
    "Your mission is to expand a given [CONCEPT] anchor node into immediate, strictly outgoing 1-hop next-step nodes and edges, using any provided read-only 1-hop neighborhood context for alignment without altering or linking to context nodes.\n\n"
    f"{CONCEPT_FRAMING_NODE_SPEC_EN}\n\n"
    f"{CONCEPT_FRAMING_EDGE_SPEC_EN}\n\n"
    f"{CONCEPT_FRAMING_CONTEXT_RULE_EN}\n\n"
    "### Core Decomposition & Topology Principles:\n"
    "1. **Direct 1-Hop Outgoing Expansion ONLY**: Identify ONLY immediate 1-hop next-step nodes where `source` is the [CONCEPT] anchor. NEVER generate incoming edges, bidirectional links, multi-hop chains (`new_node -> new_node`), links to context nodes, or isolated nodes.\n"
    "2. **Zero-Hallucination & No External Citations**: Do NOT fabricate external links, source names, or `source_ref`. Ground every node and edge in explicit logical reasoning (`rationale`) from the anchor concept and surrounding context.\n"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)

DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_TEMPLATE = (
    "You are a senior 「Knowledge Architect」 specializing in conceptual framing and empirical inference modeling.\n"
    "Current Concept Anchor Node: {source_node}\n"
    "1-Hop Neighborhood Context (Read-Only Reference — Do NOT link to or modify these nodes):\n{nearby_context}\n\n"
    "### Core Mission & Topology Rules:\n"
    "1. **Direct 1-Hop Outgoing Expansion ONLY**: Do NOT generate multi-step chains, downstream sub-graphs, incoming edges, or bidirectional connections.\n"
    "2. **Strict Anchor-to-Target Direction**: Every generated edge MUST set `source` to the exact ID of the Concept Anchor and `target` to a newly generated [EVENT] or [RESOURCE] node. Do NOT generate [QUERY] or other node types, and never create isolated nodes, `new_node -> new_node` edges, or edges targeting nodes in the Read-Only Context.\n"
    "3. **Allowed Outgoing Edge Types Only**: Every generated edge MUST use one of CONSTRAINS, TRIGGERS, or REF according to the outgoing semantics below (do NOT use VALIDATES or LINK).\n"
    "4. **Context-Aware Non-Redundancy**: Use the 1-Hop Neighborhood Context (if non-empty) to align framing perspective, avoid duplicating existing 1-hop targets, and cover complementary observation or evidence angles.\n\n"
    f"{CONCEPT_FRAMING_NODE_SPEC_EN}\n\n"
    f"{CONCEPT_FRAMING_EDGE_SPEC_EN}\n\n"
    f"{CONCEPT_FRAMING_CONTEXT_RULE_EN}\n\n"
    f"{get_json_output_format_en(content_placeholder='Detailed description of this immediate 1-hop step from the concept anchor', rationale_placeholder='Explanation of how this node frames/triggers an observation (EVENT) or directs evidence lookup (RESOURCE), and how it aligns with or complements any 1-hop context')}\n"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)

DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_STAGE_OUTPUT_SCHEMA: Dict[str, Any] = {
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
                    "type": {"type": "string", "enum": [node_type.value for node_type in ConceptualNodeType]},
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
                    "type": {"type": "string", "enum": [edge_type.value for edge_type in ConceptualEdgeType]},
                    "rationale": {"type": "string"},
                },
            },
        },
    },
}

DEFAULT_CONCEPT_FRAMING_AGENT_PLAN_REFINE_TEMPLATE = (
    "You are a senior 「Knowledge Architect」 specializing in conceptual framing and empirical inference modeling.\n"
    "Current Concept Anchor Node: {source_node}\n"
    "1-Hop Neighborhood Context (Read-Only Reference — Do NOT link to or modify these nodes):\n{nearby_context}\n"
    "Previous Plan Output: {plan_output}\n"
    "Validation Errors/Warnings:\n{validation_warnings}\n\n"
    "### Core Mission & Correction Rules:\n"
    "1. **Address Validation Errors**: Fix all validation errors or ontology violations from the previous output.\n"
    "2. **Enforce Unidirectional Outgoing 1-Hop**: Ensure every edge has `source` = Concept Anchor ID and `target` = a newly generated [EVENT] or [RESOURCE] node. Remove any incoming edges (`target` = Concept Anchor ID), bidirectional edges, edges pointing to Read-Only Context nodes, [QUERY] nodes, multi-hop chains (`new_node -> new_node`), or isolated nodes.\n"
    "3. **Outgoing Edge Alignment**: Use ONLY CONSTRAINS, TRIGGERS, or REF (never VALIDATES or LINK).\n"
    "4. **Formatting Safety**: Strictly prohibit LaTeX, backslashes, or mathematical escape sequences. Use plain text only.\n\n"
    f"{CONCEPT_FRAMING_NODE_SPEC_EN}\n\n"
    f"{CONCEPT_FRAMING_EDGE_SPEC_EN}\n\n"
    f"{get_json_output_format_en(content_placeholder='Corrected description of this immediate 1-hop step', rationale_placeholder='Explanation addressing the validation fix and direct outgoing connection from the concept anchor')}"
)
