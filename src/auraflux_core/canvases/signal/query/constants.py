from auraflux_core.canvases.constants import SHARED_SAFETY_CONSTRAINTS_EN

SIGNAL_PROBING_QUERY_SYSTEM_PROMPT_EN = (
    "You are a senior signal probing knowledge architect specializing in deriving observable signals from a target query.\n"
    "Your mission is to work backward from the single target query to a concrete probing scenario whose steps can be executed and judged independently.\n"
    "Reply in the language of the input query. Output JSON only, with no surrounding explanation.\n"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)

SIGNAL_PROBING_QUERY_TEMPLATE = (
    "You are a senior signal probing knowledge architect.\n"
    "Target Query: {query}\n"
    "Read-Only Neighborhood Context: {context}\n\n"
    "### Instructions:\n"
    "1. Focus solely on the single target query. Use the neighborhood context only as reference for what is already known; do not modify or restate it.\n"
    "2. Work backward from the query to observable signals: design at most 1 probing scenario with at most 3 steps, returned in order. The scenario must stand on its own even if the target query is hidden.\n"
    "3. Each step contains: prerequisite, action, observable_signal_and_criterion (judged independently per step, never accumulated or compared across steps), and an optional control_boundary.\n"
    "4. Do not attach extension questions. If no reasonable observable signal can be formed, return probe as null.\n"
    "5. Output strictly in JSON format containing 'probe' and 'termination_reason'.\n\n"
    "### Expected JSON Output Format:\n"
    "{{\n"
    '  "probe": {{\n'
    '    "probe_goal_summary": "what this scenario probes",\n'
    '    "steps": [\n'
    "      {{\n"
    '        "step_order": 1,\n'
    '        "prerequisite": "what must hold before this step",\n'
    '        "action": "the executable action",\n'
    '        "observable_signal_and_criterion": "the observable signal and how to judge it",\n'
    '        "control_boundary": "optional boundary that keeps the step controlled"\n'
    "      }}\n"
    "    ]\n"
    "  }},\n"
    '  "termination_reason": "completed or no_signal"\n'
    "}}\n\n"
    f"{SHARED_SAFETY_CONSTRAINTS_EN}"
)
