"""
SurgAgentGymEnv – the primary SurgAgentGym environment.

Poses surgical knowledge Q&A tasks over an in-memory knowledge base.
Designed to be extended with real KB backends (vector DB, video frames, etc.)
as the SurgKnow-Bench dataset matures.

Registered as ``"SurgAgentGym/SurgAgentGymEnv-v0"``.

Tools exposed to the agent
--------------------------
* ``perceive`` – query-free visual proposal tool (available in all conditions).
* ``retrieve`` – unified knowledge-retrieval tool (enabled from ``C2`` onward
  via ``enable_retrieve`` in the condition config).
* ``submit``   – submit the final answer and terminate the episode.

Reward
------
Binary outcome reward: 1.0 if the submitted answer matches the ground truth
(case-insensitive substring match), 0.0 otherwise.

This module also includes ``SurgAgentGymNoToolEnv`` as a matched no-tool
baseline. It keeps the same task format and reward structure, but expects a
single direct answer instead of multi-step tool use.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from surgagent.core.env import SurgEnv
from surgagent.core.schema import (
    ObservationSchema,
    ParameterSchema,
    RewardSpec,
    ValidationResult,
)
from surgagent.knowledge_base.qdrant_kb import SurgKnowKB
from surgagent.toolbox.base import BaseTool, ToolResult
from surgagent.toolbox.perception_backend import PerceptionBackend, RawPerception
from surgagent.toolbox.remote import RemoteToolbox
from surgagent.toolbox.sam_proposal_backend import (
    Sam2ProposalBackend,
    Sam2ProposalBackendConfig,
)
from surgagent.toolbox.toolbox import Toolbox

from envs.surgagentgym.tools.perceive import (
    PerceiveTool,
    build_scene_description,
    draw_proposal_overlay,
    filter_proposals,
    mean_mask_confidence,
)
from configs import CONDITIONS
from envs.surgagentgym.tools.retrieve import (
    DEFAULT_MAX_CALLS_PER_SOURCE,
    KNOWLEDGE_TYPES,
    SOURCE_TYPES,
    RetrieveTool,
    normalize_source_types,
)

# Multimodal observation fields added on top of the base schema
_MULTIMODAL_OBS_FIELDS = [
    ParameterSchema(
        name="media",
        type="array",
        description=(
            "Ordered multimodal task inputs. Each item is typically a dict such as "
            "{'kind': 'image'|'video', 'role': 'primary'|'context'|'source', "
            "'path'|'url'|'data': ...}. Use one item for a single image/video "
            "or multiple items for multi-image tasks."
        ),
        required=False,
        default=None,
    ),
    ParameterSchema(
        name="context",
        type="object",
        description=(
            "Structured task context dict with optional keys such as "
            "procedure_type, patient_info, difficulty, category."
        ),
        required=False,
        default=None,
    ),
    ParameterSchema(
        name="system_config",
        type="object",
        description=(
            "Environment condition/config metadata, e.g. "
            "{condition: 'C1', visual_config: 'V1'}."
        ),
        required=False,
        default=None,
    ),
    ParameterSchema(
        name="artifacts",
        type="array",
        description=(
            "Artifacts produced by tools during this episode, accumulated "
            "across turns. Each entry is a dict with keys such as "
            "artifact_id, kind, step, and kind-specific fields (e.g. "
            "annotated_image path for a perceive_overlay)."
        ),
        required=False,
        default=None,
    ),
]


_VALID_CONDITIONS = set(CONDITIONS)
_VALID_VISUAL_CONFIGS = {"V0", "V1", "V2", "V3"}
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONDITION_CONFIG_DIR = _PROJECT_ROOT / "configs" / "conditions"
_VISUAL_CONFIG_DIR = _PROJECT_ROOT / "configs" / "visual"

# ─── Force-submit window ────────────────────────────────────────────────
# When the agent has fewer than this many steps remaining, obs.available_tools
# is narrowed to only ``submit`` so the agent cannot keep looping on
# perceive/retrieve and must commit an answer before the episode truncates.
# This closes the structural asymmetry with no-tool mode (whose submit rate
# is 100% by construction) — see issue #99 and advisor discussion on #100.
# K=2 gives the agent one visible warning turn before the final turn.
FORCE_SUBMIT_WINDOW: int = 2

# Tool-level workflow guardrail for perceive(). The prompt already tells the
# model these budgets; the env enforces them so prompt-only drift cannot keep
# adding visual observations until the backend request exceeds image limits.
MAX_PERCEIVE_CALLS_SINGLE_IMAGE: int = 2
MAX_PERCEIVE_CALLS_MULTI_FRAME: int = 3

# Per-episode budgets for retrieve(). With 4 source_types × 2 calls each we
# cap the natural total at 8; the agent is expected to use multiple sources
# rather than hammer one. Conditions can override the per-source budget and
# the enabled sources in their ``retrieval:`` block (``max_calls_per_source``,
# ``source_types``). The semantic-dedup threshold blocks near-paraphrase
# repeat queries within the same source (cosine similarity over the KB's
# dense encoder), which would otherwise return the same chunk twice.
MAX_RETRIEVE_CALLS_PER_SOURCE: int = DEFAULT_MAX_CALLS_PER_SOURCE
RETRIEVE_QUERY_SIM_THRESHOLD: float = 0.95

# Termination task codes written into ``info["termination_task"]`` by
# :meth:`SurgAgentGymEnv.step`. BatchRunner snapshots the final value onto
# each ``EpisodeRecord.metadata["termination_task"]`` for post-hoc analysis.
# Forms an initial subset of the #99 TerminationTask taxonomy; expanded
# failure codes (schema_validation_error, mllm_api_error, ...) are deferred.
TERMINATION_SUCCESS: str = "success"
TERMINATION_FORCED_SUBMIT: str = "forced_submit"
TERMINATION_MAX_STEPS_EXCEEDED: str = "max_steps_exceeded"


def _retrieve_tool_settings(retrieval_block: Any) -> dict[str, Any]:
    """Enabled sources and per-source budget from a condition's ``retrieval:`` block."""
    block = retrieval_block if isinstance(retrieval_block, dict) else {}
    max_calls = int(block.get("max_calls_per_source", MAX_RETRIEVE_CALLS_PER_SOURCE))
    if max_calls < 1:
        raise ValueError("retrieval.max_calls_per_source must be at least 1")
    return {
        "source_types": normalize_source_types(block.get("source_types", SOURCE_TYPES)),
        "max_calls_per_source": max_calls,
    }


def _validate_condition(condition: str) -> str:
    value = str(condition or "C0").strip()
    if value not in _VALID_CONDITIONS:
        raise ValueError(
            f"Unknown condition '{condition}'. "
            f"Expected one of: {sorted(_VALID_CONDITIONS)}"
        )
    return value


def _validate_visual_config(visual_config: str) -> str:
    value = str(visual_config or "V1").strip()
    if value not in _VALID_VISUAL_CONFIGS:
        raise ValueError(
            f"Unknown visual_config '{visual_config}'. "
            f"Expected one of: {sorted(_VALID_VISUAL_CONFIGS)}"
        )
    return value


def _profile_path(*, default_dir: Path, profile_name: str) -> Path:
    return (default_dir / f"{profile_name}.yaml").resolve()


def _load_yaml_mapping(path: Path, *, label: str) -> dict[str, Any]:
    try:
        import yaml  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError("pyyaml is required: pip install pyyaml") from exc

    if not path.exists():
        raise FileNotFoundError(f"{label} config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{label} config must be a mapping, got {type(raw).__name__}.")
    return dict(raw)


def _require_profile_name(config: dict[str, Any], *, key: str, expected: str, path: Path) -> None:
    actual = config.get(key)
    if actual is None:
        return
    if str(actual).strip() != expected:
        raise ValueError(
            f"Profile name mismatch in {path}: expected {key}={expected!r}, "
            f"got {actual!r}."
        )


def _bool_from_config(value: Any, *, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"Expected boolean for '{key}', got {value!r}.")


def _visual_tool_list(value: Any) -> list[str]:
    if value is None:
        return ["perceive"]
    if not isinstance(value, list):
        raise ValueError("Condition config key 'tools' must be a list.")
    parsed: list[str] = []
    seen: set[str] = set()
    for item in value:
        tool = str(item).strip()
        if not tool or tool in seen:
            continue
        parsed.append(tool)
        seen.add(tool)
    unknown = sorted(tool for tool in parsed if tool != "perceive")
    if unknown:
        raise ValueError(
            f"Condition visual tool list only supports ['perceive'], got: {unknown}"
        )
    return parsed


@dataclass
class ToolboxConfig:
    tools: list[str] = field(default_factory=lambda: ["perceive"])
    # web_search is registry-gated and off by default (issue #144). Per-condition
    # activation is a later eval decision; flip via the condition YAML's
    # ``enable_web_search: true``.
    enable_web_search: bool = False
    # Fully resolved runtime tool names, including tools implied by other
    # config blocks (for example retrieve from kb.enabled) and submit.
    resolved_tools: list[str] = field(default_factory=list)


@dataclass
class KBConfig:
    enabled: bool = True
    data_path: str | None = None
    index_path: str | None = None
    qdrant_url: str | None = None
    collection_name: str | None = None
    # Retrieval pipeline overrides (RRF + jina rerank). Read
    # from the condition YAML's ``retrieval:`` block; ``None`` falls back
    # to the defaults baked into ``QdrantKnowledgeBase`` (see
    # ``DEFAULT_RETRIEVAL`` in ``surgagent/knowledge_base/qdrant_kb.py``).
    retrieval: dict | None = None
    # Tool-side retrieve() settings from the same block.
    source_types: tuple[str, ...] = SOURCE_TYPES
    max_calls_per_source: int = MAX_RETRIEVE_CALLS_PER_SOURCE


@dataclass
class RewardConfig:
    type: str = "binary"


@dataclass
class EnvConfig:
    condition: str
    visual_config: str
    toolbox: ToolboxConfig
    kb: KBConfig
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class NoToolEnvConfig:
    mode: str = "no_tool"
    toolbox: ToolboxConfig = field(default_factory=lambda: ToolboxConfig(tools=[]))
    kb: KBConfig = field(default_factory=lambda: KBConfig(enabled=False))
    reward: RewardConfig = field(default_factory=RewardConfig)


# ──────────────────────────────────────────────────────────────────────────────
# Tools
# ──────────────────────────────────────────────────────────────────────────────


class SubmitTool(BaseTool):
    """Submit a final answer and terminate the episode.

    When an ``env`` reference is supplied, :attr:`tool_schema` attaches a
    task-aware ``params`` schema via ``params_schema_override``, making
    the tool-mode submission shape match the no-tool DirectAnswer shape
    (issue #100). With ``env=None`` the legacy schemaless behaviour
    applies.
    """

    name = "submit"
    description = "Submit your final answer to the question."
    # ``answer`` type is ``any`` so StepEngine's ``validate_params`` skips
    # runtime type checking. The actual shape is enforced token-level by the
    # contract's task-aware ``params_schema_override`` (list of strings for
    # label/triplet tasks, rubric dict for cvs/skill, etc.). Declaring
    # ``type="string"`` here would cause the engine to reject any non-string
    # answer (e.g. the list ``["grasper", "hook"]``) before SubmitTool's
    # ``execute()`` runs, leaving the episode to truncate at max_steps
    # without ever seeing a real submission.
    parameters = [
        ParameterSchema(
            name="answer",
            type="any",
            description="Your final answer. Shape follows the active task.",
            required=True,
        )
    ]

    def __init__(self, env: Any = None) -> None:
        super().__init__(knowledge_base=None)
        self._env = env

    @property
    def tool_schema(self):  # type: ignore[override]
        ts = super().tool_schema
        task_name = self._current_task_name()
        if task_name is None:
            return ts
        from surgagent.agents.structured_output.text import submit_answer_schema  # noqa: PLC0415
        bbox_convention = "normalized_01"
        if self._env is not None:
            # BatchRunner pins ``perceive_bbox_convention`` from the active
            # grounding contract. Submit shares the same frame so the agent
            # can paste ``bbox_2d`` straight from perceive into the answer
            # payload without any client-side rescaling.
            bbox_convention = getattr(self._env, "perceive_bbox_convention", "normalized_01")
        ts.params_schema_override = {
            "type": "object",
            "properties": {
                "answer": submit_answer_schema(
                    task_name, bbox_convention=bbox_convention,
                ),
            },
            "required": ["answer"],
            "additionalProperties": False,
        }
        return ts

    def _current_task_name(self) -> str | None:
        if self._env is None:
            return None
        task = getattr(self._env, "_current_task", None)
        if isinstance(task, dict):
            meta = task.get("metadata") or {}
            name = meta.get("task")
            if name:
                return str(name)
        return None

    def execute(self, answer: Any = "") -> ToolResult:
        # Task-aware schema can yield native list/dict for answer. Preserve
        # the raw value so downstream storage / evaluator sees typed data,
        # not a json-dumps stringified round-trip.
        return ToolResult(
            output=answer,
            success=True,
            terminate=True,
            metadata={"submitted_answer": answer},
        )


# ──────────────────────────────────────────────────────────────────────────────
# Environment
# ──────────────────────────────────────────────────────────────────────────────

class SurgAgentGymEnv(SurgEnv):
    """Primary environment for the SurgAgentGym framework.

    Tasks are dicts with ``"goal"`` (question) and ``"answer"`` (ground truth).
    If no task is provided at reset time, a default demo task is used.

    Extend this class to add multimodal inputs (video frames, reports) by
    overriding ``_get_initial_observation`` and declaring additional fields
    via ``observation_schema``.
    """

    observation_schema = ObservationSchema.with_extra(*_MULTIMODAL_OBS_FIELDS)
    reward_spec = RewardSpec(
        type="binary",
        range=(0.0, 1.0),
        terminal=True,
        stepwise=False,
        description=(
            "1.0 if the submitted answer contains the ground-truth string "
            "(case-insensitive substring match), 0.0 otherwise."
        ),
    )

    _DEFAULT_TASK = {
        "id": "demo-0",
        "goal": "What is pneumoperitoneum?",
        "answer": "pneumoperitoneum",
    }

    def __init__(
        self,
        max_steps: int = 10,
        condition: str = "C1",
        visual_config: str = "V1",
        perception_model_id: str | None = None,
        visual_device: str | None = None,
        toolbox_url: str | None = None,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        # Must be set before super().__init__() calls _build_toolbox().
        self._apply_condition_profile(condition=condition)
        self._apply_visual_profile(
            visual_config=visual_config,
            perception_model_id=perception_model_id,
            visual_device=visual_device,
        )
        self._refresh_env_config()
        self._toolbox_url = toolbox_url
        # Agent-side visual-window size. Propagated in from agent config so
        # PerceiveTool can render a task-aware schema whose `frame` index space
        # aligns with what the VLM actually sees (issue #96). None => fall back
        # to the media-layer frame count at resolve time.
        self.max_frames = max_frames
        # Per-episode artifact state (cleared on reset):
        #   _artifact_registry  id → entry, snapshotted into JSONL metadata
        #   _episode_artifacts  ordered list surfaced via obs["artifacts"]
        #   _accumulated_media  per-step overlay image descriptors injected
        #                       into obs["media"] so the VLM sees them same
        #                       turn (see _augment_obs for the injection point)
        self._artifact_registry: dict[str, dict[str, Any]] = {}
        self._episode_artifacts: list[dict[str, Any]] = []
        self._accumulated_media: list[dict[str, Any]] = []
        # Artifact root on disk. Defaults to ``tmp/artifact`` under cwd;
        # BatchRunner or tests may override.
        self.perception_output_dir: Path | None = None
        # Perceive bbox convention — the coordinate frame in which perceive()
        # reports proposal bboxes to the agent. Defaults to ``normalized_01``
        # (legacy [0, 1] xywh); grounding contracts set their native frame
        # via ``BatchRunner`` so the agent can paste proposal coords into a
        # submit() answer without client-side rescaling. Centralising the
        # knob on the env means PerceiveTool doesn't need to know the agent.
        self.perceive_bbox_convention: str = "normalized_01"
        self.perceive_smart_resize_factor: int = 28
        self.perceive_claude_max_long_edge: int = 1568
        # Force-submit window state: when the episode is within the last K
        # steps, ``_augment_obs`` narrows ``available_tools`` to submit-only
        # so the model cannot keep looping on perceive/retrieve and must
        # commit to an answer. This closes the structural asymmetry with
        # no-tool mode where submit rate is 100% by construction; see
        # issue #99 and advisor discussion on #100.
        self._in_force_window: bool = False
        self._perceive_call_history: list[dict[str, Any]] = []
        self._retrieve_call_history: list[dict[str, Any]] = []
        super().__init__(max_steps=max_steps, **kwargs)

    def _apply_condition_profile(
        self,
        *,
        condition: str,
    ) -> None:
        self.condition = _validate_condition(condition)
        self.condition_config_path = _profile_path(
            default_dir=_CONDITION_CONFIG_DIR,
            profile_name=self.condition,
        )
        self._condition_profile = _load_yaml_mapping(
            self.condition_config_path,
            label="condition",
        )
        _require_profile_name(
            self._condition_profile,
            key="name",
            expected=self.condition,
            path=self.condition_config_path,
        )

    def _apply_visual_profile(
        self,
        *,
        visual_config: str,
        perception_model_id: str | None,
        visual_device: str | None,
    ) -> None:
        self.visual_config = _validate_visual_config(visual_config)
        self.visual_config_path = _profile_path(
            default_dir=_VISUAL_CONFIG_DIR,
            profile_name=self.visual_config,
        )
        self._visual_profile = _load_yaml_mapping(
            self.visual_config_path,
            label="visual",
        )
        _require_profile_name(
            self._visual_profile,
            key="name",
            expected=self.visual_config,
            path=self.visual_config_path,
        )

        models_enabled_default = self.visual_config != "V0"
        models_enabled_raw = self._visual_profile.get(
            "use_visual_models",
            models_enabled_default,
        )
        self._visual_models_enabled = _bool_from_config(
            models_enabled_raw,
            key="use_visual_models",
        )
        if self.visual_config == "V0":
            self._visual_models_enabled = False

        self.perception_backend_name = str(
            self._visual_profile.get(
                "perception_backend",
                "none" if self.visual_config == "V0" else "sam_proposal",
            )
        ).strip()
        default_perception_model_id = str(
            self._visual_profile.get(
                "perception_model_id",
                "facebook/sam-vit-base",
            )
        )
        self.perception_model_id = str(
            perception_model_id
            if perception_model_id is not None
            else default_perception_model_id
        ).strip()
        self.visual_device = visual_device

        self._perception_backend: PerceptionBackend | None = None
        if self._visual_models_enabled:
            if not self.perception_model_id:
                raise ValueError(
                    "Model-backed visual config requires non-empty "
                    "perception_model_id."
                )
            self._perception_backend = self._create_perception_backend(
                self.perception_backend_name,
                self.perception_model_id,
                self.visual_device,
            )

    # Registry of supported perception backends, keyed by config name.
    _PERCEPTION_BACKEND_REGISTRY: dict[str, type] = {
        "sam2_proposal": Sam2ProposalBackend,
    }

    @classmethod
    def _create_perception_backend(
        cls,
        backend_name: str,
        model_id: str,
        device: str | None,
    ) -> PerceptionBackend:
        """Instantiate a perception backend by config name."""
        backend_cls = cls._PERCEPTION_BACKEND_REGISTRY.get(backend_name)
        if backend_cls is None:
            supported = sorted(cls._PERCEPTION_BACKEND_REGISTRY)
            raise ValueError(
                f"Unknown perception_backend '{backend_name}'. "
                f"Supported: {supported}"
            )
        return backend_cls(
            Sam2ProposalBackendConfig(model_id=model_id, device=device)
        )

    def _refresh_env_config(self) -> None:
        """Materialize runtime EnvConfig from current condition + visual profiles."""
        retrieve_default = self.condition not in {"C0", "C1"}
        retrieve_raw = self._condition_profile.get(
            "enable_retrieve", retrieve_default
        )
        kb_enabled = _bool_from_config(retrieve_raw, key="enable_retrieve")
        visual_tools = _visual_tool_list(self._condition_profile.get("tools"))
        web_search_enabled = _bool_from_config(
            self._condition_profile.get("enable_web_search", False),
            key="enable_web_search",
        )
        retrieval_block = self._condition_profile.get("retrieval")
        resolved_tools = set(visual_tools)
        if kb_enabled:
            resolved_tools.add("retrieve")
        if web_search_enabled:
            resolved_tools.add("web_search")
        resolved_tools.add("submit")
        self.env_config = EnvConfig(
            condition=self.condition,
            visual_config=self.visual_config,
            toolbox=ToolboxConfig(
                tools=visual_tools,
                enable_web_search=web_search_enabled,
                resolved_tools=sorted(resolved_tools),
            ),
            kb=KBConfig(
                enabled=kb_enabled,
                retrieval=dict(retrieval_block) if isinstance(retrieval_block, dict) else None,
                **_retrieve_tool_settings(retrieval_block),
            ),
            reward=RewardConfig(type=self.reward_spec.type),
        )

    def _resolved_tool_names(self) -> list[str]:
        tool_names = set(self.env_config.toolbox.tools)
        if self.env_config.kb.enabled:
            tool_names.add("retrieve")
        if self.env_config.toolbox.enable_web_search:
            tool_names.add("web_search")
        tool_names.add("submit")
        return sorted(tool_names)

    def _resolved_allowed_knowledge_types(self) -> list[str] | None:
        """Return the per-condition ``retrieve.knowledge_type`` whitelist.

        ``None`` means permissive (all four types accepted). The detailed
        per-condition narrowing (C1 declarative only, C2 adds procedural,
        ...) is tracked in issue #50; this method is the plumbing that
        #50 will populate.
        """
        raw = self._condition_profile.get("allowed_knowledge_types")
        if raw is None:
            return None
        if not isinstance(raw, list):
            raise ValueError(
                "Condition config key 'allowed_knowledge_types' must be a "
                f"list, got {type(raw).__name__}."
            )
        normalised: list[str] = []
        for value in raw:
            key = str(value or "").strip().lower()
            if not key:
                continue
            if key not in KNOWLEDGE_TYPES:
                raise ValueError(
                    f"Unknown knowledge_type {value!r} in condition "
                    f"'allowed_knowledge_types'. Expected any of "
                    f"{list(KNOWLEDGE_TYPES)}."
                )
            if key not in normalised:
                normalised.append(key)
        return normalised

    # ------------------------------------------------------------------
    # SurgEnv abstract interface
    # ------------------------------------------------------------------

    def _build_toolbox(self) -> Toolbox | RemoteToolbox:
        if self._toolbox_url:
            # Containerised mode: delegate all tool calls to the remote server.
            # The server handles KB access; no local KB is needed.
            return RemoteToolbox(base_url=self._toolbox_url)

        # Local mode: in-process tools with optional in-memory KB.
        kb: SurgKnowKB | None = None
        if self.env_config.kb.enabled:
            kb_config = {
                "data_path": self.env_config.kb.data_path,
                "index_path": self.env_config.kb.index_path,
                "url": self.env_config.kb.qdrant_url,
                "collection_name": self.env_config.kb.collection_name,
                "retrieval": self.env_config.kb.retrieval,
            }
            kb = getattr(self, "_kb", None) or SurgKnowKB(
                config={k: v for k, v in kb_config.items() if v is not None}
            )
        toolbox = Toolbox()
        if "perceive" in self.env_config.toolbox.tools:
            toolbox.register(PerceiveTool(env=self))
        if self.env_config.kb.enabled and kb is not None:
            toolbox.register(
                RetrieveTool(
                    knowledge_base=kb,
                    allowed_knowledge_types=self._resolved_allowed_knowledge_types(),
                    env=self,
                    source_types=self.env_config.kb.source_types,
                    max_calls_per_source=self.env_config.kb.max_calls_per_source,
                )
            )
        if self.env_config.toolbox.enable_web_search:
            toolbox.register(self._build_web_search_tool())
        toolbox.register(SubmitTool(env=self))
        self._kb = kb
        return toolbox

    def _build_web_search_tool(self):
        """Construct WebSearchTool with a backend chosen from config/env (issue #144).

        Serper is the default backend (see #135); SearXNG is a config swap.
        Serper needs SERPER_API_KEY in the environment.
        """
        from envs.surgagentgym.tools.web_search import (
            SearxngBackend,
            SerperBackend,
            WebSearchTool,
        )

        backend_name = str(
            self._condition_profile.get("web_search_backend", "serper")
        ).strip().lower()
        if backend_name == "searxng":
            base_url = self._condition_profile.get(
                "searxng_url", "http://localhost:8080"
            )
            backend = SearxngBackend(base_url=base_url)
        elif backend_name == "serper":
            api_key = os.environ.get("SERPER_API_KEY", "").strip()
            if not api_key:
                raise ValueError(
                    "web_search is enabled with the Serper backend but "
                    "SERPER_API_KEY is not set. Export SERPER_API_KEY, or set "
                    "'web_search_backend: searxng' in the condition profile."
                )
            backend = SerperBackend(api_key=api_key)
        else:
            raise ValueError(
                f"Unknown web_search_backend {backend_name!r} in the condition "
                "profile. Expected 'serper' or 'searxng'."
            )
        return WebSearchTool(backend=backend, env=self)

    def _build_knowledge_base(self) -> SurgKnowKB | None:
        # In remote mode the KB lives inside the container; nothing local needed.
        if self._toolbox_url:
            return None
        if self.env_config.kb.enabled:
            if hasattr(self, "_kb") and getattr(self, "_kb") is not None:
                return getattr(self, "_kb")
            kb_config = {
                "data_path": self.env_config.kb.data_path,
                "index_path": self.env_config.kb.index_path,
                "url": self.env_config.kb.qdrant_url,
                "collection_name": self.env_config.kb.collection_name,
                "retrieval": self.env_config.kb.retrieval,
            }
            self._kb = SurgKnowKB(config={k: v for k, v in kb_config.items() if v is not None})
            return self._kb
        return None

    def _get_initial_observation(self) -> dict[str, Any]:
        # Artifacts are per-episode; drop any accumulation from a prior run.
        self._artifact_registry.clear()
        self._episode_artifacts.clear()
        self._accumulated_media.clear()
        self._perceive_call_history.clear()
        self._retrieve_call_history.clear()
        # Force-submit window state is also per-episode; _augment_obs will
        # recompute on each step but reset here so an initial obs from a
        # fresh episode never carries a stale True flag.
        self._in_force_window = False
        return self._task_observation()

    def _augment_obs(self, base_obs: dict[str, Any]) -> dict[str, Any]:
        # Keep task-level fields such as goal/context/media visible on every step.
        obs = super()._augment_obs({**self._task_observation(), **base_obs})
        obs["system_config"] = {
            "condition": self.env_config.condition,
            "visual_config": self.env_config.visual_config,
            "tools": self._resolved_tool_names(),
        }

        # Force-submit window: when fewer than FORCE_SUBMIT_WINDOW steps
        # remain, narrow available_tools to only ``submit``. The flag is
        # read by step() to tag the next submit as forced vs voluntary.
        # Skipped at ``_step_count == 0`` (reset) and once the episode has
        # already truncated (``_step_count >= max_steps``), since those obs
        # are never consumed to take another action.
        remaining = self.max_steps - self._step_count
        perceive_exhausted = self._perceive_budget_exhausted()
        retrieve_exhausted = self._retrieve_budget_exhausted()
        in_window = self._step_count > 0 and 0 < remaining <= FORCE_SUBMIT_WINDOW
        # Per-tool budget filtering: drop only the tool whose budget is used
        # up, so e.g. C2's retrieve stays available after perceive runs out
        # (and vice-versa). The hard force-submit window (step budget tight)
        # still narrows to submit only — that case has no headroom for any
        # follow-up tool call.
        exhausted_tools = set()
        if perceive_exhausted:
            exhausted_tools.add("perceive")
        if retrieve_exhausted:
            exhausted_tools.add("retrieve")
        any_filter_active = in_window or bool(exhausted_tools)
        if any_filter_active:
            available = obs.get("available_tools", []) or []
            if in_window:
                # Step budget tight — submit only.
                obs["available_tools"] = [
                    t for t in available
                    if isinstance(t, dict) and t.get("name") == "submit"
                ]
                reason = (
                    f"Only {remaining} step(s) remain. Other tools disabled; "
                    "submit your best answer now."
                )
            else:
                # Drop only exhausted tools; keep the remainder + submit.
                obs["available_tools"] = [
                    t for t in available
                    if isinstance(t, dict) and t.get("name") not in exhausted_tools
                ]
                kept = [
                    t.get("name") for t in obs["available_tools"]
                    if isinstance(t, dict) and t.get("name") != "submit"
                ]
                if kept:
                    reason = (
                        f"{', '.join(sorted(exhausted_tools))} budget exhausted. "
                        f"You may still call {', '.join(sorted(kept))} or submit."
                    )
                else:
                    reason = (
                        "all tool budgets exhausted. Submit your best answer now."
                    )
            # ``_in_force_window`` is the strict "agent has no choice but to
            # submit" flag: it gates the BaseAgent prompt's "MUST call submit
            # now" line and the env's ``forced_submit`` termination tag.
            # Set it only when the post-filter ``available_tools`` truly has
            # no non-submit options. Per-tool budget exhaustion that still
            # leaves another tool callable (e.g. C2 perceive exhausted but
            # retrieve usable) is communicated via ``obs.force_submit``
            # informational fields below, not via this strict flag.
            non_submit_remaining = [
                t for t in obs["available_tools"]
                if isinstance(t, dict) and t.get("name") != "submit"
            ]
            self._in_force_window = not non_submit_remaining
            obs["force_submit"] = {
                "active": self._in_force_window,
                "remaining_steps": remaining,
                "reason": reason,
                "perceive_budget_exhausted": perceive_exhausted,
                "retrieve_budget_exhausted": retrieve_exhausted,
                "exhausted_tools": sorted(exhausted_tools),
            }
        else:
            self._in_force_window = False
        # Visual channel: overlays produced during this episode are appended
        # to obs["media"]. Because env.step() invokes the tool (which appends
        # to ``_accumulated_media``) *before* this method runs, the overlay
        # just produced is visible in the very same ``obs`` that env.step()
        # returns to the agent — no one-turn delay. We do NOT drain, so
        # overlays from earlier turns also persist until episode end.
        if self._accumulated_media:
            existing = list(obs.get("media") or [])
            existing.extend(self._accumulated_media)
            obs["media"] = existing
        # Text channel: full ordered artifact list for agent reasoning and
        # for downstream evaluator resolution via artifact_id.
        if self._episode_artifacts:
            obs["artifacts"] = list(self._episode_artifacts)
        return obs

    # Placeholder a task template uses to state how many frames the model is
    # actually shown. It cannot be filled by the dataloader: the goal is
    # rendered before interval expansion, and the final count also depends on
    # the agent's ``max_frames``. The env is the first place that knows it —
    # and it is the same number ``_visual_frame_total`` advertises as perceive's
    # ``frame`` range, so prompt and tool schema can never disagree.
    _FRAME_COUNT_PLACEHOLDER = "{n_frames}"

    def _fill_frame_count(self, goal: str) -> str:
        """Substitute ``{n_frames}`` with the frames this episode really shows.

        Deliberately the only per-episode slot: absolute position in the
        procedure is NOT offered. Phase is close to monotone in time, so
        stating "3 s in" lets a model answer early episodes from a clock prior
        (one it can even look up with web_search) instead of from the image —
        the metric would stop separating perception from prior-matching.

        A template that does not use the placeholder is returned untouched. If
        the count is unknown, the line carrying it is dropped whole rather than
        shipping a literal ``{n_frames}`` to the model.
        """
        if not isinstance(goal, str) or self._FRAME_COUNT_PLACEHOLDER not in goal:
            return goal
        n = self._visual_frame_total()
        if n <= 0:
            n = len(self._task_media(self._current_task or {}) or [])
        if n <= 0:
            kept = [
                line for line in goal.split("\n")
                if self._FRAME_COUNT_PLACEHOLDER not in line
            ]
            while kept and not kept[-1].strip():
                kept.pop()
            return "\n".join(kept)
        return goal.replace(self._FRAME_COUNT_PLACEHOLDER, str(n))

    def _task_observation(self) -> dict[str, Any]:
        task = self._current_task or self._DEFAULT_TASK
        if isinstance(task, dict):
            self._current_task = task
        goal = task.get("goal", "") if isinstance(task, dict) else str(task)
        goal = self._fill_frame_count(goal)
        obs: dict[str, Any] = {"goal": goal}
        if isinstance(task, dict):
            # Only attach task media on the initial observation (step 0).
            # After the agent's first turn, every subsequent obs is built
            # post-step (``_step_count >= 1``); re-injecting the full
            # multi-frame task list there caused the agent's evenly-spaced
            # downsample to round to different indices each time the list
            # grew by 1 (one extra perceive overlay per call), silently
            # leaking previously-skipped task frames into mid-episode obs.
            # Skipping the re-injection guarantees: step 0 = task frames
            # (capped by max_frames), step ≥ 1 = only ``_accumulated_media``
            # (perceive overlays). The conversation history already carries
            # the task frames sent at step 0, so the model never loses
            # access to them.
            if getattr(self, "_step_count", 0) == 0:
                media = self._task_media(task)
                if media:
                    obs["media"] = media
            ctx = self._task_context(task)
            if ctx:
                obs["context"] = ctx
            metadata = task.get("metadata")
            if isinstance(metadata, dict) and metadata:
                obs["metadata"] = metadata
        return obs

    # Keys that must never be forwarded to the MLLM via context.
    _INTERNAL_CONTEXT_KEYS: frozenset[str] = frozenset({
        "surgery_type", "label_space", "phase_hint",
        "vec_idx", "video_id", "instrument",
        "frame_path", "image_path", "image_url", "images",
        # interval-expansion operational fields
        "expand_interval_media", "interval_start_sec", "interval_end_sec",
        "video_fps", "interval_media_basename",
    })

    @classmethod
    def _task_context(cls, task: dict[str, Any]) -> dict[str, Any] | None:
        ctx = task.get("context")
        if not isinstance(ctx, dict):
            return None
        cleaned = {k: v for k, v in ctx.items() if k not in cls._INTERNAL_CONTEXT_KEYS}
        return cleaned or None

    @classmethod
    def _task_media(cls, task: dict[str, Any]) -> list[dict[str, Any]] | None:
        media = task.get("media")
        if isinstance(media, list):
            normalised = [dict(item) for item in media if isinstance(item, dict)]
            if normalised:
                return normalised
        return cls._legacy_task_media(task)

    @staticmethod
    def _legacy_task_media(task: dict[str, Any]) -> list[dict[str, Any]] | None:
        media: list[dict[str, Any]] = []

        video_path = task.get("video_path")
        if isinstance(video_path, str) and video_path:
            media.append({
                "kind": "video",
                "role": "source",
                "path": video_path,
            })

        context = task.get("context") if isinstance(task.get("context"), dict) else {}
        frame_path = context.get("frame_path")
        if isinstance(frame_path, str) and frame_path:
            image_item: dict[str, Any] = {
                "kind": "image",
                "role": "primary",
                "path": frame_path,
            }
            for key in ("frame_index", "timestamp_sec"):
                if key in context:
                    image_item[key] = context[key]
            media.append(image_item)

        video_frames = task.get("video_frames")
        if isinstance(video_frames, list):
            has_primary_image = any(item.get("kind") == "image" for item in media)
            for frame in video_frames:
                if frame in (None, ""):
                    continue
                media.append({
                    "kind": "image",
                    "role": "context" if has_primary_image else "primary",
                    "data": frame,
                    "mime_type": "image/jpeg",
                })
                has_primary_image = True

        return media or None

    def configure(
        self,
        *,
        condition: str | None = None,
        visual_config: str | None = None,
    ) -> None:
        """Update condition/visual configuration and refresh local tool wiring."""
        next_condition = condition if condition is not None else self.condition
        next_visual = visual_config if visual_config is not None else self.visual_config
        self._apply_condition_profile(condition=next_condition)
        self._apply_visual_profile(
            visual_config=next_visual,
            perception_model_id=self.perception_model_id,
            visual_device=self.visual_device,
        )
        self._refresh_env_config()
        if self._toolbox_url:
            return
        self.toolbox = self._build_toolbox()
        self.engine.toolbox = self.toolbox

    def _perceive_budget(self, *, is_multiframe: bool | None = None) -> int:
        if is_multiframe is None:
            is_multiframe = self._is_multiframe_task()
        if is_multiframe:
            return MAX_PERCEIVE_CALLS_MULTI_FRAME
        return MAX_PERCEIVE_CALLS_SINGLE_IMAGE

    def _perceive_budget_exhausted(self) -> bool:
        # Before a task is loaded/reset, there is no active episode budget.
        if self._current_task is None:
            return False
        return len(self._perceive_call_history) >= self._perceive_budget()

    def _retrieve_budget_exhausted(self) -> bool:
        """True iff every enabled source_type has hit its per-source cap.

        The cap is the condition's ``max_calls_per_source`` (default
        :data:`MAX_RETRIEVE_CALLS_PER_SOURCE`); the total budget is the
        implicit sources × cap. Used by ``_augment_obs`` to remove retrieve
        from ``available_tools`` once no further call could possibly succeed.
        """
        if self._current_task is None:
            return False
        kb_cfg = self.env_config.kb
        per_src = self._retrieve_calls_per_source()
        return all(
            per_src.get(s, 0) >= kb_cfg.max_calls_per_source for s in kb_cfg.source_types
        )

    def _retrieve_calls_per_source(self) -> dict[str, int]:
        """Count retrieve calls grouped by source_type."""
        out: dict[str, int] = {}
        for c in self._retrieve_call_history:
            st = c.get("source_type") or ""
            if st:
                out[st] = out.get(st, 0) + 1
        return out

    def retrieve_guard_error(
        self,
        *,
        query: str = "",
        source_type: str = "",
        encode_fn: Any = None,
    ) -> str | None:
        """Return error string if retrieve() should be rejected this turn.

        Two layers (mirroring :meth:`_perceive_guard_error`):

          1. **Per-source cap** (the condition's ``max_calls_per_source``,
             default ``MAX_RETRIEVE_CALLS_PER_SOURCE``): reject if this
             source_type has already hit its cap.
          2. **Semantic dedup**: reject a query that repeats an earlier query
             on the same source_type -- identical text, or (when
             ``encode_fn`` is provided) cosine similarity ≥
             ``RETRIEVE_QUERY_SIM_THRESHOLD``.

        ``encode_fn`` should be a ``Callable[[str], np.ndarray]`` (typically
        ``kb._encoder.encode_one``). Called by :class:`RetrieveTool` before
        delegating to the KB.
        """
        st = (source_type or "").strip().lower()
        kb_cfg = self.env_config.kb
        max_calls = kb_cfg.max_calls_per_source
        same_source = [
            c for c in self._retrieve_call_history
            if c.get("source_type") == st
        ]
        # Layer 1: per-source cap
        if len(same_source) >= max_calls:
            per_src = self._retrieve_calls_per_source()
            remaining = [
                s for s in kb_cfg.source_types
                if per_src.get(s, 0) < max_calls
            ]
            if remaining:
                hint = (
                    f"Try a different source_type ({' / '.join(remaining)})"
                    ", or submit your best answer."
                )
            else:
                hint = (
                    "All source_types are exhausted; submit your best answer."
                )
            return (
                f"retrieve budget exhausted for source_type={st!r}: already "
                f"called {len(same_source)}/{max_calls} "
                f"time(s) on this source. " + hint
            )
        # Layer 2: dedup against every earlier call on this source
        cur_q = (query or "").strip().lower()
        if not same_source or not cur_q:
            return None
        if any(cur_q == (prior.get("query") or "").strip().lower() for prior in same_source):
            return (
                f"Repeated retrieve call rejected: query is identical "
                f"to the prior call on source_type={st!r}. Use a "
                "materially different query (different sub-question or "
                "complementary concept), or switch source_type."
            )
        if encode_fn is not None:
            try:
                import numpy as np
                v_new = np.asarray(encode_fn(query), dtype=np.float32).ravel()
                n_new = float(np.linalg.norm(v_new))
                for prior in same_source:
                    v_old = prior.get("query_embedding")
                    if v_old is None:
                        v_old = np.asarray(
                            encode_fn(prior.get("query") or ""), dtype=np.float32
                        ).ravel()
                        # Cache for future checks (cheap, ~8 KB / call)
                        prior["query_embedding"] = v_old
                    else:
                        v_old = np.asarray(v_old, dtype=np.float32).ravel()
                    n_old = float(np.linalg.norm(v_old))
                    if n_new > 0 and n_old > 0:
                        sim = float(np.dot(v_new, v_old) / (n_new * n_old))
                        if sim >= RETRIEVE_QUERY_SIM_THRESHOLD:
                            return (
                                f"Near-duplicate retrieve query rejected: "
                                f"cosine similarity={sim:.3f} ≥ "
                                f"{RETRIEVE_QUERY_SIM_THRESHOLD} to the prior "
                                f"call on source_type={st!r}. Phrase a "
                                "materially different question or pick "
                                "another source_type."
                            )
            except Exception:  # noqa: BLE001 — fall back to allow on encode failure
                pass
        return None

    def record_retrieve_call(
        self,
        *,
        query: str,
        knowledge_type: str = "",
        source_type: str = "",
        query_embedding: Any = None,
    ) -> None:
        """Append a successful retrieve call to the per-episode history.

        Stores the optional pre-computed ``query_embedding`` so the next
        guard check on the same source can do its similarity comparison
        without re-embedding.
        """
        record: dict[str, Any] = {
            "query": query,
            "knowledge_type": knowledge_type,
            "source_type": (source_type or "").strip().lower(),
            "step": getattr(self, "_step_count", 0),
        }
        if query_embedding is not None:
            record["query_embedding"] = query_embedding
        self._retrieve_call_history.append(record)

    def _record_retrieve_media(
        self,
        *,
        query: str,  # noqa: ARG002 — retained for log-trace symmetry with perceive
        results: list,
    ) -> int:
        """Push video frames from retrieve() into ``obs["media"]``.

        Unlike perceive (which renders a *new* SoM overlay JPG and so gets
        a registry artifact_id for evaluator resolution), retrieve only
        *references* frames the KB already indexed. There is nothing for
        downstream code to resolve by id, so we don't register an artifact
        entry — the frame paths in ``obs["media"]`` are sufficient for both
        the VLM's same-turn perception and post-hoc analysis from the
        rollout JSONL. Returns the number of frames injected.
        """
        if not results:
            return 0
        step_idx = max(0, getattr(self, "_step_count", 0) - 1)
        n_added = 0
        for r in results:
            src = (getattr(r, "source_type", "") or "")
            if src not in {"tutorial_video", "case_record"}:
                continue
            md = dict(getattr(r, "metadata", {}) or {})
            image_paths = list(md.get("image_paths") or [])
            n = len(image_paths)
            role = (
                "retrieve_video_frame" if src == "tutorial_video"
                else "retrieve_case_frame"
            )
            for i, path in enumerate(image_paths):
                self._accumulated_media.append({
                    "kind": "image",
                    "role": role,
                    "path": path,
                    "step": step_idx,
                    "frame_idx": i,
                    "n_frames": n,
                    "unit_id": r.unit_id,
                })
                n_added += 1
        return n_added

    def _web_figure_root(self) -> Path:
        """Where web_search figures are written — deliberately NOT the perceive dir.

        perceive's artifact root is pointed at node-local ``/tmp`` by the run
        scripts (Lustre was hitting ENOSPC and overlays are large and numerous),
        which means it is wiped when the job ends. That is fine for overlays:
        the viewer redraws them client-side from the recorded proposals. A
        web_search figure has no such fallback — the bytes are the only copy,
        the source URL may rot, and losing them makes a delivered-figure
        trajectory unreviewable. They are also cheap: capped at 4 per page and
        only for full/summary calls (5 figures across a 308-episode run).

        Default is repo-relative and therefore persistent; ``WEB_FIGURE_DIR``
        overrides it. The run id keeps concurrent jobs from colliding at the
        ``<task_id>`` level, mirroring perceive's run-slug scheme.
        """
        cached = getattr(self, "_web_figure_root_cache", None)
        if cached is not None:
            return cached
        override = os.environ.get("WEB_FIGURE_DIR", "").strip()
        if override:
            root = Path(override)
        else:
            run_id = (
                os.environ.get("SLURM_JOB_ID")
                or os.environ.get("PBS_JOBID")
                or os.environ.get("LSB_JOBID")
                or "local"
            )
            root = Path("tmp") / "web_figures" / f"run-{run_id}"
        self._web_figure_root_cache = root
        return root

    def _record_web_media(self, pages: list) -> list[dict[str, Any]]:
        """Push web_search figures into ``obs["media"]`` so the vision agent
        actually sees them (issue #144). Mirrors ``_record_retrieve_media``.

        Only genuine figures (``ExtractedImage.kind == "figure"``) are injected;
        page screenshots and unreachable refs are skipped — a screenshot is not
        the referenced figure and must not reach the model as one. The
        downloaded bytes are written under the per-episode artifact dir and
        referenced by ``path`` (the channel the agent already renders).

        Returns one ``{caption, source_url, path, page}`` entry per figure that
        actually reached the observation. The caller puts these in the tool's
        ``metadata`` so the rollout JSONL records *which* figures were shown,
        not just how many — the counts alone cannot be audited after the fact,
        and the bytes live outside the record.
        """
        if not pages:
            return []
        step_idx = max(0, getattr(self, "_step_count", 0) - 1)
        task = self._current_task if isinstance(self._current_task, dict) else {}
        task_id = str(task.get("id", "unknown"))
        ep_dir = self._web_figure_root() / task_id
        delivered: list[dict[str, Any]] = []
        for p_idx, page in enumerate(pages):
            figures = [
                im for im in getattr(page, "images", [])
                if getattr(im, "data", None) is not None and getattr(im, "kind", "") == "figure"
            ]
            for i, im in enumerate(figures):
                ct = (im.content_type or "").lower()
                ext = (
                    ".png" if "png" in ct
                    else ".gif" if "gif" in ct
                    else ".webp" if "webp" in ct
                    else ".jpg"
                )
                img_path = ep_dir / f"web_step{step_idx}_p{p_idx}_img{i}{ext}"
                try:
                    ep_dir.mkdir(parents=True, exist_ok=True)
                    img_path.write_bytes(im.data)
                except OSError:
                    continue  # skip on write failure, never crash the episode
                self._accumulated_media.append({
                    "kind": "image",
                    "role": "web_search_figure",
                    "path": str(img_path.resolve()),
                    "step": step_idx,
                    "caption": im.caption,
                    "source_url": im.url,
                })
                delivered.append({
                    "caption": im.caption,
                    "source_url": im.url,
                    "path": str(img_path.resolve()),
                    "page": p_idx,
                })
        return delivered

    @staticmethod
    def _perceive_frame_key(frame: Any) -> str:
        if isinstance(frame, bool):
            return str(frame).lower()
        if isinstance(frame, int):
            return f"int:{frame}"
        return f"str:{str(frame)}"

    @staticmethod
    def _normalize_perceive_frame(frame: Any) -> Any:
        if isinstance(frame, str) and frame.strip().lower() == "original":
            return "current"
        return frame

    def _perceive_guard_error(
        self,
        *,
        frame: Any,
        granularity: str,
        is_multiframe: bool,
    ) -> str | None:
        budget = self._perceive_budget(is_multiframe=is_multiframe)
        if len(self._perceive_call_history) >= budget:
            return (
                f"perceive budget exhausted: already called perceive "
                f"{len(self._perceive_call_history)}/{budget} time(s). "
                "You must now call submit with your best answer."
            )

        frame_key = self._perceive_frame_key(frame)
        for call in self._perceive_call_history:
            if call.get("frame_key") == frame_key and call.get("granularity") == granularity:
                return (
                    "Repeated perceive call rejected: perceive() is deterministic "
                    f"for frame={frame!r}, granularity={granularity!r}. "
                    "If you still need more visual evidence, call perceive with "
                    "a different granularity (for example coarse -> fine) or a "
                    "different frame if budget remains. Otherwise submit your "
                    "best answer."
                )
        return None

    def _record_perceive_call(
        self,
        *,
        frame: Any,
        granularity: str,
        is_multiframe: bool,
    ) -> None:
        self._perceive_call_history.append({
            "frame": frame,
            "frame_key": self._perceive_frame_key(frame),
            "granularity": granularity,
            "is_multiframe": is_multiframe,
            "step": getattr(self, "_step_count", 0),
        })

    @staticmethod
    def _format_perceive_choice(*, frame: Any, granularity: str) -> str:
        frame_value = repr(frame) if isinstance(frame, str) else str(frame)
        return f"perceive(frame={frame_value}, granularity='{granularity}')"

    def _perceive_guardrail_action_hint(
        self,
        *,
        frame: Any,
        granularity: str,
        is_multiframe: bool,
    ) -> str:
        """Build a next-action hint after a rejected perceive call.

        The hint is based on the currently registered toolbox, so C1/C0 never
        mention retrieve while C2/C3/C4 can.
        """
        blocked = self._format_perceive_choice(
            frame=frame, granularity=granularity
        )
        choices: list[str] = []

        budget = self._perceive_budget(is_multiframe=is_multiframe)
        if len(self._perceive_call_history) < budget:
            alt = "fine" if granularity == "coarse" else "coarse"
            frame_key = self._perceive_frame_key(frame)
            alt_used = any(
                c.get("frame_key") == frame_key and c.get("granularity") == alt
                for c in self._perceive_call_history
            )
            if not alt_used:
                choices.append(self._format_perceive_choice(frame=frame, granularity=alt))

        tool_names = set(self.toolbox.names()) if getattr(self, "toolbox", None) else set()
        if "retrieve" in tool_names:
            choices.append("retrieve(...)")
        choices.append("submit")

        return (
            f"Do not call {blocked} again. "
            f"Allowed next choices: {', '.join(choices)}."
        )

    def _perceive_guardrail_result(
        self,
        *,
        error: str,
        frame: Any,
        granularity: str,
        is_multiframe: bool,
    ) -> ToolResult:
        budget = self._perceive_budget(is_multiframe=is_multiframe)
        action_hint = self._perceive_guardrail_action_hint(
            frame=frame,
            granularity=granularity,
            is_multiframe=is_multiframe,
        )
        return ToolResult(
            output={
                "granularity": granularity,
                "proposals": [],
                "proposal_count": 0,
                "scene_description": "perceive() was not executed.",
                "phase_estimate": None,
                "mean_mask_confidence": 0.0,
                "visual_config": self.visual_config,
                "perceive_guardrail": {
                    "blocked": True,
                    "reason": error,
                    "calls_used": len(self._perceive_call_history),
                    "budget": budget,
                    "frame": frame,
                    "granularity": granularity,
                },
                "action_hint": action_hint,
            },
            success=False,
            error=error,
            metadata={
                "visual_config": self.visual_config,
                "backend": self.perception_backend_name,
                "proposal_count": 0,
                "raw_proposal_count": 0,
                "model_used": False,
                "guardrail_blocked": True,
                "perceive_calls_used": len(self._perceive_call_history),
                "perceive_budget": budget,
                "frame": frame,
                "granularity": granularity,
                "action_hint": action_hint,
            },
        )

    def _run_perceive(self, frame: Any = "current", granularity: str = "coarse") -> ToolResult:
        frame = self._normalize_perceive_frame(frame)
        granularity_value = str(granularity or "coarse").strip().lower()
        # Multi-frame default (issue #96): when the task is multi-frame and
        # the agent didn't pass an explicit integer index, default to the
        # middle of the visual window (matches advisor Q1 pivotal-frame
        # decision). Single-image tasks fall through to the primary fallback
        # in _resolve_image_path unchanged.
        is_multiframe = self._is_multiframe_task()
        frame_was_int = isinstance(frame, int) and not isinstance(frame, bool)
        if is_multiframe and not frame_was_int:
            n_visual = self._visual_frame_total()
            if n_visual > 0:
                frame = n_visual // 2
                frame_was_int = True
        guard_error = self._perceive_guard_error(
            frame=frame,
            granularity=granularity_value,
            is_multiframe=is_multiframe,
        )
        if guard_error is not None:
            return self._perceive_guardrail_result(
                error=guard_error,
                frame=frame,
                granularity=granularity_value,
                is_multiframe=is_multiframe,
            )
        self._record_perceive_call(
            frame=frame,
            granularity=granularity_value,
            is_multiframe=is_multiframe,
        )
        image_path = self._resolve_image_path(frame=frame)

        if self.visual_config == "V0":
            return ToolResult(
                output={
                    "granularity": granularity_value,
                    "proposals": [],
                    "proposal_count": 0,
                    "scene_description": "No candidate regions were proposed.",
                    "phase_estimate": None,
                    "mean_mask_confidence": 0.0,
                    "visual_config": self.visual_config,
                    "image_path": image_path,
                },
                success=False,
                error="perceive() is unavailable in V0 (raw frame only).",
                metadata={
                    "visual_config": self.visual_config,
                    "backend": "none",
                    "proposal_count": 0,
                    "raw_proposal_count": 0,
                    "model_used": False,
                    "image_path": image_path,
                },
            )

        raw_perception = RawPerception()
        model_used = False
        model_error = ""
        if not self._visual_models_enabled or self._perception_backend is None:
            model_error = "Visual model backend is disabled by configuration."
        elif image_path is None:
            model_error = "No image path found in task media/context."
        else:
            try:
                raw_perception = self._perception_backend.infer(image_path=image_path)
                model_used = True
            except Exception as exc:  # noqa: BLE001
                model_error = str(exc)

        if not model_used:
            return ToolResult(
                output={
                    "granularity": granularity_value,
                    "proposals": [],
                    "proposal_count": 0,
                    "scene_description": "No candidate regions were proposed.",
                    "phase_estimate": None,
                    "mean_mask_confidence": 0.0,
                    "visual_config": self.visual_config,
                    "image_path": image_path,
                },
                success=False,
                error=(
                    "Model-backed perceive() failed: "
                    f"{model_error or 'unknown error'}"
                ),
                metadata={
                    "visual_config": self.visual_config,
                    "backend": self.perception_backend_name,
                    "proposal_count": 0,
                    "raw_proposal_count": 0,
                    "model_used": False,
                    "model_error": model_error,
                    "image_path": image_path,
                },
            )

        filtered = filter_proposals(raw_perception, granularity=granularity_value) # return a list of Proposal objects
        # Renumber so the JSON id matches the number stamped on the overlay.
        # The backend assigns ``proposal_id`` in its raw emission order, but
        # ``filter_proposals`` then sorts (by score x area_ratio for coarse)
        # and truncates to top-K, while ``draw_proposal_overlay`` labels each
        # region with its *list position*. The two therefore diverge: 232 of
        # 343 positions (68%) across the C1/C3 debug sweep carried an id that
        # was not its position. Since the agent reads the marks off the image,
        # a stale id silently binds a proposal's score/area to a different
        # region than the one it is looking at.
        #
        # Safe to mutate in place: ``raw_perception`` is rebuilt on every call
        # (no cache), and past this point only ``len(raw_perception.proposals)``
        # is read. Geometry, ordering and filtering are all untouched — this
        # only relabels.
        for index, proposal in enumerate(filtered, start=1): # enumerate the filtered proposals starting from 1 (overlay labels are 1-based)
            proposal.proposal_id = str(index) # "1", "2", ...
        # Emit bbox / center in the convention the current agent expects —
        # [0, 1] xywh by default, or the grounding-native frame when
        # ``BatchRunner`` has propagated the contract's ``PERCEIVE_BBOX_CONVENTION``.
        public_proposals = [
            proposal.to_public_dict(
                image_width=raw_perception.image_width,
                image_height=raw_perception.image_height,
                convention=self.perceive_bbox_convention,
                smart_resize_factor=self.perceive_smart_resize_factor,
                claude_max_long_edge=self.perceive_claude_max_long_edge,
            )
            for proposal in filtered
        ]
        proposal_count = len(public_proposals)
        mean_score = mean_mask_confidence(filtered)
        scene_description = build_scene_description(filtered)
        backend_metadata = raw_perception.backend_metadata or {}

        # ── Artifact generation: render SoM-style overlay and register. ──
        artifact_id: str | None = None
        annotated_image_path: str | None = None

        if filtered:
            output_root = self.perception_output_dir or (
                Path("tmp") / "artifact"
            )
            task = self._current_task if isinstance(self._current_task, dict) else {}
            task_id = str(task.get("id", "unknown"))
            # Use the 0-based step_idx so artifact naming matches
            # BatchRunner's `StepRecord.step` (also 0-based). env.step()
            # increments `_step_count` to 1 before this tool runs, so subtract
            # 1. Clamp to 0 for direct `_run_perceive` calls (e.g. in tests)
            # that don't go through env.step().
            step_idx = max(0, getattr(self, "_step_count", 0) - 1)
            ep_dir = Path(output_root) / task_id
            artifact_id = f"perceive-{task_id}-step{step_idx}"
            if is_multiframe and frame_was_int:
                jpg_path = ep_dir / (
                    f"step_{step_idx}_{granularity_value}_f{int(frame)}.jpg"
                )
            else:
                jpg_path = ep_dir / f"step_{step_idx}_{granularity_value}.jpg"

            try:
                draw_proposal_overlay(image_path, filtered, jpg_path)
            except Exception as exc:  # noqa: BLE001
                return ToolResult(
                    output={
                        "granularity": granularity_value,
                        "proposals": [],
                        "proposal_count": 0,
                        "scene_description": "Overlay rendering failed.",
                        "phase_estimate": None,
                        "mean_mask_confidence": 0.0,
                        "visual_config": self.visual_config,
                        "image_path": image_path,
                    },
                    success=False,
                    error=(
                        "perceive() generated proposals but overlay "
                        f"rendering failed: {type(exc).__name__}: {exc}. "
                        f"image_path={image_path}."
                    ),
                    metadata={
                        "visual_config": self.visual_config,
                        "backend": self.perception_backend_name,
                        "proposal_count": 0,
                        "raw_proposal_count": len(raw_perception.proposals),
                        "model_used": True,
                        "overlay_error": str(exc),
                        "image_path": image_path,
                    },
                )

            annotated_image_path = str(jpg_path.resolve())
            entry = {
                "artifact_id": artifact_id,
                "kind": "perceive_overlay",
                "step": step_idx,
                "granularity": granularity_value,
                "annotated_image": annotated_image_path,
                "n_proposals": len(filtered),
            }
            self._artifact_registry[artifact_id] = entry
            self._episode_artifacts.append(entry)
            self._accumulated_media.append({
                "kind": "image",
                "role": "perceive_overlay",
                "path": annotated_image_path,
                "artifact_id": artifact_id,
                "step": step_idx,
            })

        output: dict[str, Any] = {
            "granularity": granularity_value,
            "proposals": public_proposals,
            "proposal_count": proposal_count,
            "scene_description": scene_description,
            "phase_estimate": None,
            "mean_mask_confidence": mean_score,
            "visual_config": self.visual_config,
            "image_path": image_path,
        }
        if is_multiframe and frame_was_int:
            output["frame_used"] = int(frame)
            output["frame_total"] = self._visual_frame_total()
        if artifact_id is not None:
            output["artifact_id"] = artifact_id
        if annotated_image_path is not None:
            output["annotated_image"] = annotated_image_path

        return ToolResult(
            output=output,
            success=True,
            metadata={
                "visual_config": self.visual_config,
                "backend": self.perception_backend_name,
                "proposal_count": proposal_count,
                "raw_proposal_count": len(raw_perception.proposals),
                "model_used": True,
                "model_error": None,
                "image_path": image_path,
                "backend_model_id": backend_metadata.get("model_id"),
                "artifact_id": artifact_id,
                "annotated_image": annotated_image_path,
            },
        )

    def _resolve_image_path(self, frame: Any = "current") -> str | None:
        frame = self._normalize_perceive_frame(frame)
        if isinstance(frame, Path):
            return self._resolve_candidate_path(str(frame))
        if isinstance(frame, str):
            frame_value = frame.strip()
            if frame_value and frame_value.lower() != "current":
                return self._resolve_candidate_path(frame_value)
        if isinstance(frame, dict):
            raw = frame.get("path") or frame.get("url")
            if isinstance(raw, str) and raw.strip():
                return self._resolve_candidate_path(raw.strip())

        task = self._current_task if isinstance(self._current_task, dict) else {}
        media = self._task_media(task) if isinstance(task, dict) else None
        if not media:
            return None

        # Multi-frame branch (issue #96): agent passes an int index into the
        # visual window (0..max_frames-1). Map it to a concrete interval-role
        # media item by uniform-sampling the 1fps media layer. Use the shared
        # ``_interval_frames`` helper so the schema's index space and the
        # frame→path mapping here agree on what counts as an interval frame
        # (including the leading ``primary`` seed tagged by the dataloader).
        if isinstance(frame, int) and not isinstance(frame, bool):
            interval_frames = self._interval_frames()
            if interval_frames:
                n_media = len(interval_frames)
                n_visual = self.max_frames or n_media
                if n_visual <= 1 or n_media <= 1:
                    media_idx = 0
                elif n_visual >= n_media:
                    media_idx = min(frame, n_media - 1)
                else:
                    media_idx = round(frame * (n_media - 1) / (n_visual - 1))
                media_idx = max(0, min(media_idx, n_media - 1))
                chosen = interval_frames[media_idx]
                raw = chosen.get("path") or chosen.get("url")
                if isinstance(raw, str) and raw.strip():
                    return self._resolve_candidate_path(raw.strip())

        image_item: dict[str, Any] | None = None
        for item in media:
            if not isinstance(item, dict):
                continue
            if item.get("kind") == "image" and item.get("role") == "primary":
                image_item = item
                break
        if image_item is None:
            for item in media:
                if isinstance(item, dict) and item.get("kind") == "image":
                    image_item = item
                    break
        if image_item is None:
            return None

        raw = image_item.get("path") or image_item.get("url")
        if not isinstance(raw, str) or not raw.strip():
            return None
        return self._resolve_candidate_path(raw.strip())

    def _interval_frames(self) -> list[dict[str, Any]]:
        """Return the image items covering the multi-frame interval.

        The dataloader's ``expand_interval_media`` tags the first expanded
        second as ``role="primary"`` (not ``"interval_start"``) and only
        later seconds carry ``interval_*`` roles. We include that leading
        primary here so the returned list covers the full visual window the
        agent sees, keeping the ``frame`` index space aligned with what
        ``_downsample_media_for_prompt`` passes to the VLM. Single-image
        tasks (``primary`` only, no ``interval_*`` entry) still return an
        empty list, preserving the single-image code path byte-for-byte.
        """
        task = self._current_task if isinstance(self._current_task, dict) else {}
        media = self._task_media(task) if isinstance(task, dict) else None
        if not media:
            return []
        interval_like = [
            item for item in media
            if isinstance(item, dict)
            and item.get("kind") == "image"
            and str(item.get("role", "")).startswith("interval")
        ]
        if not interval_like:
            return []
        result: list[dict[str, Any]] = []
        first = media[0] if isinstance(media[0], dict) else {}
        if first.get("role") == "primary" and first.get("kind") == "image":
            result.append(first)
        result.extend(interval_like)
        return result

    def _is_multiframe_task(self) -> bool:
        """True iff the current task's media has any interval-role frame."""
        return bool(self._interval_frames())

    def _visual_frame_total(self) -> int:
        """Index-space size agent sees for `frame` in multi-frame tasks.

        Uses env.max_frames (agent visual-window size) when set, but caps
        it by the available interval-media count so the advertised frame
        index space stays aligned with the frames actually present for
        the task. Without this cap, short intervals (e.g. 3 expanded
        frames with max_frames=8) would surface frame indices 3..7 that
        all clamp to the last media item in ``_resolve_image_path`` ——
        the exact deterministic-duplication pattern the prompt flags as
        a bad call.  Falls back to the media-layer count when the agent
        side didn't propagate a visual-window size.
        """
        n_media = len(self._interval_frames())
        if n_media == 0:
            return 0
        if self.max_frames:
            return min(self.max_frames, n_media)
        return n_media

    @staticmethod
    def _resolve_candidate_path(raw_path: str) -> str:
        path = Path(raw_path)
        candidates = [
            path,
            Path.cwd() / raw_path,
            Path("data") / raw_path,
            Path.cwd() / "data" / raw_path,
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate.resolve())
        return raw_path

    def compute_outcome_reward(self, info: dict[str, Any]) -> float:
        task = self._current_task or self._DEFAULT_TASK
        ground_truth = task.get("answer", "") if isinstance(task, dict) else ""

        submitted = info.get("tool_result", {}).get("output", "")
        ground_truth_text = self._normalize_answer_text(ground_truth)
        submitted_text = self._normalize_answer_text(submitted)

        if not ground_truth_text:
            return 0.0

        return 1.0 if ground_truth_text.lower() in submitted_text.lower() else 0.0

    def step(
        self, action: str, **params: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Tool-using step with force-submit aware termination tagging.

        Calls ``SurgEnv.step`` and post-annotates ``info`` with a
        ``termination_task`` code so analyses can separate voluntary
        submissions (``"success"``) from those issued while the
        force-submit window had narrowed available_tools (``"forced_submit"``),
        and from truncations with no submit (``"max_steps_exceeded"``).

        The ``_in_force_window`` flag was set by the previous turn's
        ``_augment_obs`` based on the pre-submit ``_step_count``, which is
        exactly the obs the agent consumed to decide this submit. That
        makes it the right signal for "was this submit forced?".
        """
        in_force = bool(self._in_force_window)
        obs, reward, terminated, truncated, info = super().step(action, **params)
        if terminated:
            info["termination_task"] = (
                TERMINATION_FORCED_SUBMIT if in_force else TERMINATION_SUCCESS
            )
        elif truncated:
            info["termination_task"] = TERMINATION_MAX_STEPS_EXCEEDED
        info["force_submit_window_active"] = in_force
        return obs, reward, terminated, truncated, info

    @staticmethod
    def _normalize_answer_text(value: Any) -> str:
        """Best-effort text normalization for quick reward robustness."""
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (int, float, bool)):
            return str(value)
        if isinstance(value, (list, tuple, dict)):
            try:
                return json.dumps(value, ensure_ascii=False, sort_keys=True)
            except TypeError:
                return str(value)
        return str(value)


class SurgAgentGymNoToolEnv(SurgAgentGymEnv):
    """No-tool baseline environment with the same task format."""

    def __init__(self, max_steps: int = 1, **kwargs: Any) -> None:
        super().__init__(max_steps=max_steps, toolbox_url=None, **kwargs)

    def _refresh_env_config(self) -> None:
        """Materialize a no-tool-specific config snapshot.

        No-tool runs should not inherit tool-environment condition / visual
        capability metadata because those knobs no longer affect runtime
        action availability. Keep only the pieces that remain semantically
        true for the direct-answer baseline.
        """
        self.env_config = NoToolEnvConfig(
            reward=RewardConfig(type=self.reward_spec.type),
        )

    def _build_toolbox(self) -> Toolbox:
        return Toolbox()

    def _build_knowledge_base(self) -> None:
        return None

    def _augment_obs(self, base_obs: dict[str, Any]) -> dict[str, Any]:
        obs = SurgEnv._augment_obs(self, {**self._task_observation(), **base_obs})
        obs["system_config"] = {
            "mode": "no_tool",
            "tools": [],
        }
        return obs

    def step(
        self, action: str, **params: Any
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self._step_count += 1
        elapsed = time.time() - self._episode_start_time

        answer = self._extract_answer(action, params)
        success = bool(answer)
        error = "" if success else "No final answer provided."

        self.chat.add_message(
            role="assistant",
            content=answer or "[no answer]",
            metadata={"step": self._step_count, "mode": "single_turn"},
        )

        result = {
            "action": action,
            "params": params,
            "output": answer,
            "success": success,
            "error": error,
        }
        info: dict[str, Any] = {
            "step": self._step_count,
            "elapsed": elapsed,
            "tool": None,
            "tool_params": params,
            "tool_result": result,
            "tool_success": success,
            "tool_metadata": {"submitted_answer": answer},
            "submitted_answer": answer,
            "validation": ValidationResult(),
            "validation_errors": [],
            "validation_warnings": [],
            "execution_mode": "single_turn",
            # Single-turn no-tool mode: the agent has exactly one chance to
            # answer (submit rate is 100% by construction). There's no
            # force-submit window concept here, so always tag "success" when
            # the model gave a non-empty answer.
            "termination_task": (
                TERMINATION_SUCCESS if success else TERMINATION_MAX_STEPS_EXCEEDED
            ),
            "force_submit_window_active": False,
        }

        obs = self._augment_obs(result)
        reward = self.compute_outcome_reward(info)
        return obs, reward, True, False, info

    @staticmethod
    def _extract_answer(action: str, params: dict[str, Any]) -> str:
        if isinstance(params.get("answer"), str):
            return params["answer"].strip()
        return str(action).strip()
