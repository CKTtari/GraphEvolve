"""Typed artifacts exchanged by the research agent, coding agent, and executor."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

RESEARCH_VARIANTS = ('full', 'flat-retrieval', 'flat-methods', 'flat-memory', 'no-remeasurement', 'no-priority')
RESEARCH_DECISION_MODES = ('direct', 'slate')


class MutationClass(StrEnum):
    """The allowed scope of one experiment's change."""

    CONFIGURATION = "configuration"
    COMPOSITION = "composition"
    IMPLEMENTATION = "implementation"
    RECOVERY = "recovery"


class MethodDescriptor(BaseModel):
    """A compact description of what an experiment changes.

    It lets the path graph compare methods by their declared ingredients instead
    of treating every experiment title as an unrelated text string.
    """

    family: str = "unspecified"
    components: dict[str, str] = Field(default_factory=dict)
    changed_factors: list[str] = Field(default_factory=list)
    target_scope: str = "global"


class TaskContract(BaseModel):
    """What a task adapter may provide without supplying a predictor."""

    task_id: str
    description: str
    workspace_template: str
    allowed_data_paths: list[str]
    solution_entrypoint: str = "solution.py"
    smoke_command: list[str] = Field(default_factory=list)
    test_command: list[str] = Field(default_factory=list)
    run_command: list[str]
    evaluation_command: list[str] = Field(default_factory=list)
    private_evaluator_dir: str | None = None
    private_evaluation_command: list[str] = Field(default_factory=list)
    execution_isolation: Literal["process", "container"] = "process"
    metric_file: str = "metrics.json"
    required_outputs: list[str] = Field(default_factory=list)
    metric_name: str
    auxiliary_metric_names: list[str] = Field(default_factory=list)
    metric_constraints: dict[str, float] = Field(default_factory=dict)
    maximize_metric: bool = True
    allow_self_reported_metric: bool = False
    timeout_seconds: int = Field(default=1800, ge=1)
    # `timeout_seconds` is retained for older adapters and task contracts.  It
    # is no longer used as an implicit per-command kill switch.  Long-running
    # experiments are checked periodically and are bounded by the research
    # session deadline or this explicit hard cap when one is requested.
    execution_check_interval_seconds: int = Field(default=300, ge=1)
    execution_hard_timeout_seconds: int | None = Field(default=None, ge=1)
    # Keep a small tail of the research budget for final output, trajectory
    # writing and a last repair decision.  A candidate must fit before this
    # reserve is consumed; it is not counted as a research round.
    finalization_reserve_seconds: int = Field(default=60, ge=0)
    # Repair is an internal technical loop.  It must not be confused with the
    # number of research rounds.  The large safety cap prevents a broken
    # adapter from spinning forever; RecoveryAgent can stop much earlier.
    max_repair_steps: int = Field(default=100, ge=1, le=1000)
    # Candidate-contract replanning is separate from code repair. Bound
    # consecutive unmeasured replans so paraphrased impossible requirements
    # cannot consume the entire session without a research result.
    max_replan_steps: int = Field(default=8, ge=1, le=100)
    # Kept for contract compatibility. Semantic review failures no longer
    # auto-abandon a candidate; RecoveryAgent must explicitly choose that
    # action. The hard repair-step and shared-time limits remain safety guards.
    max_semantic_review_retries: int = Field(default=3, ge=1, le=10)
    # Kept only so older task contracts can still be loaded.  Runtime code does
    # not use it as the research-round budget.
    max_repair_attempts: int | None = Field(default=None, ge=0, le=1000)
    minimum_iterations: int = Field(default=1, ge=1)
    # Deprecated compatibility fields.  Current runtime selection is derived
    # from the method graph and measured evidence; these values are ignored.
    search_policy: Literal["breadth", "balanced", "depth"] = "balanced"
    exploration_rounds: int = Field(default=0, ge=0, le=50)
    allowed_dependencies: list[str] = Field(default_factory=list)
    editable_paths: list[str] = Field(default_factory=list)
    protected_paths: list[str] = Field(default_factory=lambda: ["task_contract.json"])
    # Adapter-defined protocol/data identity; never a model-generated condition.
    evaluation_context: dict[str, str] = Field(default_factory=dict)
    execution_mode: Literal['experiment', 'probe'] = 'experiment'
    # Adapter-owned facts from public inputs, not prior experiment outcomes.
    # Stable within a run and visible to every role before it chooses a method.
    public_context: dict[str, Any] = Field(default_factory=dict)

    @field_validator("run_command")
    @classmethod
    def command_is_not_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("run_command must contain at least one command token")
        return value

    def llm_context(self) -> dict[str, Any]:
        """Task facts the research roles may see; never disclose private paths."""

        context = self.model_dump(
            exclude={
                "private_evaluator_dir",
                "private_evaluation_command",
                "max_repair_steps",
                "max_replan_steps",
                "max_semantic_review_retries",
                "max_repair_attempts",
                "search_policy",
                "exploration_rounds",
                "timeout_seconds",
            }
        )
        if self.private_evaluator_dir or self.private_evaluation_command:
            context["metric_boundary"] = (
                "The independent evaluator computes the primary metric after the "
                "solution writes its required outputs. Private labels and the "
                "resulting primary score are unavailable to solution code. "
                "Code may report public validation metrics, but must not print, "
                "guess, or hard-code the private score."
            )
        if self.execution_mode == 'probe':
            context['metric_boundary'] = (
                'This action runs only the declared scoped diagnostic command. '
                'Report actual observations and required probe files. '
                'The full evaluator is not invoked and a primary score is not required.')
        context["execution_policy"] = {
            "check_interval_seconds": self.execution_check_interval_seconds,
            "hard_timeout_seconds": self.execution_hard_timeout_seconds,
            "legacy_timeout_seconds_is_not_a_kill_switch": True,
            "research_budget_is_the_outer_deadline": True,
        }
        return context


class ResearchState(BaseModel):
    task_id: str
    iteration: int
    remaining_seconds: int
    best_metric: float | None = None
    incumbent_metric: float | None = None
    incumbent_variant_id: str | None = None
    plateau_rounds: int = 0
    research_round: int = 0
    repair_step: int = 0
    recent_facts: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    graph_context: list[dict[str, Any]] = Field(default_factory=list)
    path_hints: list[dict[str, Any]] = Field(default_factory=list)
    portfolio_context: list[dict[str, Any]] = Field(default_factory=list)
    memory_context: list[dict[str, Any]] = Field(default_factory=list)
    method_pool: list[dict[str, Any]] = Field(default_factory=list)
    memory_graph_context: dict[str, Any] = Field(default_factory=dict)


class HypothesisArtifact(BaseModel):
    observation: str
    hypothesis: str
    evidence_needed: list[str]
    comparison_plan: str
    adoption_condition: str
    fallback_condition: str


class ChangeRequestArtifact(BaseModel):
    action_id: str | None = None
    policy_version: str | None = None
    title: str
    mutation_class: MutationClass
    relation: Literal["deepen", "ablate", "combine", "explore", "recover"] = "explore"
    relation_warning: str | None = None
    research_question: str
    parent_variant_id: str | None = None
    start_from_template: bool = Field(default=False, description=(
        "Start an independent experiment from the protected task template, without inheriting a solution. "
        "Leave parent_variant_id null and cite motivating results in evidence_parent_ids."))
    # The code parent says which workspace/version is edited.  These optional
    # IDs say which measured outcomes informed the research decision; there
    # may be more than one and they do not imply code inheritance.
    evidence_parent_ids: list[str] = Field(default_factory=list)
    allowed_files: list[str] = Field(default_factory=list)
    required_invariants: list[str] = Field(default_factory=list)
    # A measured method is not re-run merely because it remains on the
    # frontier. This is required only for an intentional repeat with a new
    # seed, fold, or other declared protocol change.
    repeat_reason: str | None = None
    expected_gain: float = Field(default=0.0, ge=0.0)
    information_gain: float = Field(default=0.0, ge=0.0)
    estimated_seconds: int = Field(default=60, ge=1)
    failure_risk: float = Field(default=0.0, ge=0.0, le=1.0)
    rationale: str
    method: MethodDescriptor = Field(default_factory=MethodDescriptor)

    def research_estimates(self) -> dict[str, float | int | None]:
        """Expose declared forecasts without turning omitted numbers into evidence."""
        return {key: getattr(self, key) if key in self.model_fields_set else None for key in (
            'expected_gain', 'information_gain', 'estimated_seconds', 'failure_risk')}


class CandidateProposalArtifact(BaseModel):
    """A dynamically sized batch of executable method nodes.

    The LLM should return only the small set of directions that helps answer
    the current question. Existing frontier candidates are merged with new
    proposals before ranking, so a round does not need to invent padded or
    duplicate methods.
    """

    candidates: list[ChangeRequestArtifact] = Field(default_factory=list)
    discovery_complete: bool = False
    discovery_reason: str = ""


class CandidateSelectionArtifact(BaseModel):
    selected_index: int = Field(ge=0)
    reason: str


class ResearchPlanArtifact(BaseModel):
    """Consider concrete alternatives before recording the shared decision note."""

    proposals: CandidateProposalArtifact
    hypothesis: HypothesisArtifact


class FileEdit(BaseModel):
    """One constrained source edit proposed by the Coding Agent.

    Existing files default to one exact, unique snippet replacement.  A symbol
    replacement is available when a whole function/class must change, and an
    explicit rewrite is reserved for replacing the declared solution entrypoint.
    """

    operation: Literal["create", "replace", "replace_symbol", "rewrite"]
    path: str
    old_text: str | None = None
    symbol: str | None = None
    new_text: str
    purpose: str

    @model_validator(mode="after")
    def validate_edit(self) -> FileEdit:
        if self.operation == "create" and (self.old_text is not None or self.symbol):
            raise ValueError("create edits must not include old_text or symbol")
        if self.operation == "replace" and (not self.old_text or self.symbol):
            raise ValueError("replace edits require old_text and no symbol")
        if self.operation == "replace_symbol" and (not self.symbol or self.old_text):
            raise ValueError("replace_symbol edits require symbol and no old_text")
        if self.operation == "rewrite" and (self.old_text or self.symbol):
            raise ValueError("rewrite edits replace the complete entrypoint")
        return self


class CodePlanArtifact(BaseModel):
    summary: str
    affected_interfaces: list[str] = Field(default_factory=list)
    invariant_checks: list[str] = Field(default_factory=list)
    execution_checks: list[dict[str, Any]] = Field(default_factory=list)
    expected_test: str
    edits: list[FileEdit] = Field(min_length=1)


class ImplementationReviewArtifact(BaseModel):
    """A pre-execution review of the realized code change.

    The review is deliberately separate from the research assessment.  It
    checks whether the edit actually implements the selected question and
    preserves the declared comparison target; it does not judge the metric.
    """

    passed: bool
    decision: Literal["pass", "repair", "replan"] = "repair"
    replan_required: bool = False
    scope_ok: bool = True
    invariants_ok: bool = True
    summary: str
    checks: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    candidate_adjustments: list[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    passed: bool
    checks: list[dict[str, Any]]


class EvaluationUnit(BaseModel):
    unit_id: str
    value: float = Field(allow_inf_nan=False)
    block: str


class EvaluationEvidence(BaseModel):
    """Independent evaluator's aligned units for an arithmetic-mean metric."""

    context: dict[str, str]
    metric_name: str
    aggregation: Literal["mean"] = "mean"
    units: list[EvaluationUnit] = Field(min_length=1)


class RunArtifact(BaseModel):
    action_id: str | None = None
    policy_version: str | None = None
    result_kind: Literal['experiment', 'probe'] = 'experiment'
    command: list[str]
    return_code: int
    timed_out: bool
    wall_seconds: float
    stdout: str
    stderr: str
    evaluation_return_code: int | None = None
    evaluation_stdout: str = ""
    evaluation_stderr: str = ""
    smoke_return_code: int | None = None
    test_return_code: int | None = None
    metric: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    metric_constraints_passed: bool | None = None
    output_files: list[str] = Field(default_factory=list)
    termination_reason: str | None = None
    budget_exhausted: bool = False
    incomplete_metrics: dict[str, float] = Field(default_factory=dict)
    execution_checkpoints: list[dict[str, Any]] = Field(default_factory=list)
    evaluation_evidence: EvaluationEvidence | None = None
    comparison: dict[str, Any] = Field(default_factory=dict)
    # Coding report about realized components, distinct from measured evidence.
    implementation_summary: str = ""


class ExecutionDecisionArtifact(BaseModel):
    """Decision made from a live checkpoint of a still-running experiment."""

    action: Literal["continue", "terminate"] = "continue"
    reason: str


class AssessmentArtifact(BaseModel):
    decision: Literal["adopt", "evidence", "recovery", "defer", "stop"]
    reason: str
    reusable_conclusion: str | None = None
    applicable_conditions: list[str] = Field(default_factory=list)
    next_question: str | None = None
    # Evidence loops must state whether the current comparison remains open.
    # A resolved or inconclusive question is closed instead of automatically
    # spawning another near-duplicate Evidence Agent call.
    question_status: Literal["open", "resolved", "inconclusive", "frontier"] = "open"


class RecoveryArtifact(BaseModel):
    failure_class: str
    diagnosis: str
    repair_directions: list[str]
    preserve_question: bool
    return_to_reflection_reason: str
    action: Literal["continue_repair", "switch_implementation", "abandon_candidate", "replan_candidate"] = "continue_repair"


class PathNode(BaseModel):
    variant_id: str
    iteration: int | None = None
    title: str
    parent_variant_id: str | None = None
    measurement_source_variant_id: str | None = None
    evidence_parent_ids: list[str] = Field(default_factory=list)
    relation: Literal["deepen", "ablate", "combine", "explore", "recover"] = "explore"
    relation_warning: str | None = None
    mutation_class: MutationClass
    question: str
    change_logic: str = ""
    implementation_summary: str = ""
    evidence_summary: str
    applicable_conditions: list[str] = Field(default_factory=list)
    metric: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    wall_seconds: float | None = None
    failure_risk: float = 0.0
    status: Literal[
        "adopted",
        "promising",
        "deferred",
        "needs_evidence",
        "failed",
        "abandoned",
    ]
    method: MethodDescriptor = Field(default_factory=MethodDescriptor)
    evaluation_context: dict[str, str] = Field(default_factory=dict)
    comparison: dict[str, Any] = Field(default_factory=dict)
    result_kind: Literal['experiment', 'probe'] = 'experiment'
    action_id: str | None = None
    policy_version: str | None = None


class CandidatePath(BaseModel):
    variant_id: str
    parent_variant_id: str | None = None
    title: str
    relation: Literal["deepen", "ablate", "combine", "explore", "recover"]
    expected_gain: float = Field(ge=0.0)
    information_gain: float = Field(ge=0.0)
    estimated_seconds: int = Field(ge=1)
    failure_risk: float = Field(ge=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    method: MethodDescriptor = Field(default_factory=MethodDescriptor)
    evaluation_context: dict[str, str] = Field(default_factory=dict)


class ValueWeights(BaseModel):
    alpha: float = Field(default=1.0, ge=0.0)
    beta: float = Field(default=1.0, ge=0.0)
    gamma: float = Field(default=1.0, ge=0.0)
    delta: float = Field(default=1.0, ge=0.0)
    exploration: float = Field(default=0.35, ge=0.0)

    @classmethod
    def for_stage(cls, remaining_fraction: float, has_incumbent: bool) -> ValueWeights:
        """Set transparent search priorities from experiment stage, not task names.

        Early rounds value information; once a reliable incumbent exists, direct
        improvement matters more; near the deadline, cost and failure risk rise.
        The interpolation is deterministic and recorded with every ranking.
        """
        fraction = min(1.0, max(0.0, remaining_fraction))
        if not has_incumbent:
            return cls(alpha=0.8, beta=1.2, gamma=0.9, delta=1.0, exploration=0.25)
        if fraction < 0.25:
            return cls(alpha=1.0, beta=0.8, gamma=1.3, delta=1.3, exploration=0.45)
        if fraction > 0.5:
            return cls(alpha=1.2, beta=1.0, gamma=1.0, delta=1.1, exploration=0.30)
        return cls(alpha=1.0, beta=1.0, gamma=1.1, delta=1.15, exploration=0.40)

    @classmethod
    def for_search_policy(
        cls, policy: str, iteration: int, exploration_rounds: int
    ) -> ValueWeights:
        """Choose how strongly the ranker values information versus direct gain.

        ``breadth`` spends early iterations distinguishing alternatives,
        ``depth`` favors improving a supported direction, and ``balanced``
        moves from the former to the latter after the configured exploration
        rounds.  These are planning weights, not learned model parameters.
        """

        if policy == "breadth":
            return cls(alpha=0.65, beta=1.55, gamma=0.85, delta=0.95)
        if policy == "depth":
            return cls(alpha=1.45, beta=0.75, gamma=1.05, delta=1.10)
        if iteration <= max(0, exploration_rounds):
            return cls(alpha=0.85, beta=1.25, gamma=0.90, delta=1.00)
        return cls(alpha=1.25, beta=0.95, gamma=1.00, delta=1.10)


class ContextPolicy(BaseModel):
    model_config = ConfigDict(extra='forbid')
    method_limit: int = Field(default=6, ge=1, le=24)
    memory_limit: int = Field(default=4, ge=0, le=16)
    depth: int = Field(default=2, ge=0, le=6)
    direction: Literal['ancestors', 'descendants', 'both'] = 'both'
    edge_types: list[Literal['lineage', 'evidence', 'related', 'execution', 'candidate', 'replan', 'similarity']] = Field(
        default_factory=lambda: ['lineage', 'evidence'])
    context_characters: int = Field(default=40000, ge=8000, le=80000)


class ResearchPolicy(BaseModel):
    model_config = ConfigDict(extra='forbid')
    guidance: str = Field(default='', max_length=4000)
    weights: ValueWeights = Field(default_factory=ValueWeights)
    context: ContextPolicy = Field(default_factory=ContextPolicy)


class ResearchSkillEdit(BaseModel):
    model_config = ConfigDict(extra='forbid')
    operation: Literal['add', 'replace', 'retire']
    rule_id: str = Field(pattern=r'^[a-z][a-z0-9-]{0,39}$')


class ResearchRevision(BaseModel):
    """An Agent's falsifiable, scoped revision of how to conduct research."""
    model_config = ConfigDict(extra='forbid')
    prior_expectation: str = Field(min_length=1, max_length=800)
    revised_rule: str = Field(min_length=1, max_length=1200)
    applies_when: str = Field(min_length=1, max_length=800)
    reconsider_when: str = Field(min_length=1, max_length=800)
    supporting_ids: list[str] = Field(default_factory=list, max_length=8)
    challenging_ids: list[str] = Field(default_factory=list, max_length=8)
    skill_edit: ResearchSkillEdit | None = Field(default=None,
        description='Optional incremental edit to one scoped project research skill rule when enabled')

    @model_validator(mode='after')
    def grounded(self) -> ResearchRevision:
        if not self.supporting_ids and not self.challenging_ids:
            raise ValueError('A research revision must cite observed project evidence')
        if set(self.supporting_ids) & set(self.challenging_ids):
            raise ValueError('Explain mixed evidence in the rule; do not label one record both support and challenge')
        return self


class ContextQuery(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['methods', 'memory', 'artifact', 'file', 'deployment']
    ids: list[str] = Field(default_factory=list, max_length=24)
    query: str = Field(default='', max_length=1000)
    direction: Literal['ancestors', 'descendants', 'both'] = 'both'
    edge_types: list[str] = Field(default_factory=lambda: ['lineage', 'evidence'])
    depth: int = Field(default=2, ge=0, le=6)
    limit: int = Field(default=8, ge=1, le=24)
    path: str | None = None
    offset: int = Field(default=1, ge=1)
    lines: int = Field(default=80, ge=1, le=200)


class ProbeSpec(BaseModel):
    model_config = ConfigDict(extra='forbid')
    requires_implementation: bool = True
    command: list[str] = Field(min_length=1)
    scope: str = Field(min_length=1, max_length=2000)
    observation: str = Field(min_length=1, max_length=2000)
    required_outputs: list[str] = Field(default_factory=list)


class CandidateUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    candidate_id: str
    status: Literal['active', 'paused', 'retired']
    reason: str = Field(min_length=1, max_length=1500)


class DecisionTest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question: str = Field(min_length=1, max_length=1200)
    current_choice: str = Field(min_length=1, max_length=500)
    outcome_actions: list[str] = Field(min_length=1, max_length=4)


class ReviewTrigger(BaseModel):
    """A researcher-selected condition on already mature deployment feedback."""
    model_config = ConfigDict(extra='forbid')
    window_sessions: int = Field(ge=2, le=252)
    rank_ic_below: float = Field(ge=-1, le=1)


class ResearchActionArtifact(BaseModel):
    model_config = ConfigDict(extra='forbid')
    action: Literal['query', 'probe', 'evaluate', 'compare', 'experiment', 'adjust', 'stop']
    reason: str = Field(min_length=1, max_length=3000)
    candidates: list[ChangeRequestArtifact] = Field(default_factory=list, max_length=12)
    selected_index: int | None = Field(default=None, ge=0)
    candidate_id: str | None = None
    query: ContextQuery | None = None
    probe: ProbeSpec | None = None
    policy: ResearchPolicy | None = None
    policy_revision: ResearchRevision | None = None
    candidate_updates: list[CandidateUpdate] = Field(default_factory=list, max_length=24)
    evidence_ids: list[str] = Field(default_factory=list, max_length=24)
    comparison_variant_ids: list[str] = Field(default_factory=list, max_length=4)
    decision_test: DecisionTest | None = None
    selection_basis: Literal['initial', 'measured_superiority', 'exploratory', 'continuation'] | None = Field(
        default=None, description='On stop: initial selects the first measured recipe before any deployment; measured_superiority requires a positive same-condition paired gain over the deployed recipe; exploratory permits a switch without that evidence; continuation keeps the recipe. Omit on other actions.')
    selected_version_id: str | None = Field(default=None, description='Only action=stop chooses deployment; omit for other actions.')
    next_review_after_sessions: int | None = Field(default=None, ge=1, le=504,
        description='Only action=stop schedules the next review; omit for other actions.')
    review_trigger: ReviewTrigger | None = Field(default=None,
        description='Only action=stop sets a future review trigger; omit for other actions.')
    shadow_variant_id: str | None = Field(default=None,
        description='Optional measured recipe to track beside the live model when the task enables shadow review.')
    deployment_update: Literal['refit', 'retain', 'promote_shadow'] = Field(default='refit',
        description='On stop: refit on mature labels, retain a deployed fit, or promote the exact observed shadow fit. '
                    'Promotion requires the measured shadow recipe ID. Omit for other actions.')

    @model_validator(mode='after')
    def validate_action(self) -> ResearchActionArtifact:
        command_probe = self.action == 'probe' and self.probe is not None and not self.probe.requires_implementation
        needs_selection = not (command_probe and not self.candidates and self.candidate_id is None and self.selected_index is None)
        if self.action in {'probe', 'experiment'} and needs_selection:
            if self.candidate_id is None and (self.selected_index is None or self.selected_index >= len(self.candidates)):
                raise ValueError('execution needs an existing candidate_id or a valid selected_index')
            if self.candidate_id is not None and self.selected_index is not None:
                raise ValueError('choose an existing candidate or a supplied candidate, not both')
        if self.action == 'probe' and self.probe is None:
            raise ValueError('probe needs command, scope and observation')
        if self.action == 'query' and self.query is None:
            raise ValueError('query needs a ContextQuery')
        if self.action == 'compare' and len(set(self.comparison_variant_ids)) < 2:
            raise ValueError('compare needs at least two distinct measured versions')
        if self.action == 'evaluate' and not self.comparison_variant_ids:
            raise ValueError('evaluate needs at least one measured version')
        if self.selected_version_id is not None and self.action != 'stop':
            raise ValueError('selected_version_id chooses deployment when stopping research')
        if self.selection_basis is not None and self.action != 'stop':
            raise ValueError('selection_basis describes deployment when stopping research')
        if self.deployment_update == 'promote_shadow' and self.selected_version_id is None:
            raise ValueError('promote_shadow requires the observed shadow recipe ID')
        if (self.next_review_after_sessions is not None or self.review_trigger is not None
                or self.shadow_variant_id is not None
                or self.deployment_update != 'refit') and self.action != 'stop':
            raise ValueError('deployment and next-review choices belong to stop')
        if (self.action == 'adjust' and self.policy is None and not self.candidate_updates
                and not (self.policy_revision and self.policy_revision.skill_edit)):
            raise ValueError('adjust needs a policy or candidate updates')
        if self.policy_revision is not None and self.action != 'stop' and (
            self.action != 'adjust' or (self.policy is None and not self.policy_revision.skill_edit)
        ):
            raise ValueError('policy_revision accompanies stop, or adjust with an updated policy')
        return self


class ResearchDecisionSlate(BaseModel):
    """Executable alternatives proposed before the system collects option-specific evidence."""

    model_config = ConfigDict(extra='forbid')
    alternatives: list[ResearchActionArtifact] = Field(min_length=1, max_length=4)
    only_viable_reason: str | None = Field(default=None, min_length=1, max_length=700)
    _rejected_alternatives: list[dict[str, str]] = PrivateAttr(default_factory=list)
    _referenced_draft_ids: dict[int, str] = PrivateAttr(default_factory=dict)

    @model_validator(mode='wrap')
    @classmethod
    def preserve_valid_alternatives(cls, raw, handler):
        if not isinstance(raw, dict) or not isinstance(raw.get('alternatives'), list):
            return handler(raw)
        supplied = raw['alternatives']
        if not 1 <= len(supplied) <= 4:
            return handler(raw)
        accepted, rejected, referenced_draft_ids = [], [], {}
        for index, item in enumerate(supplied, 1):
            referenced_id = None
            if (isinstance(item, dict) and item.get('candidate_id') and not item.get('candidates')
                    and item.get('selected_index') == 0):
                # An archived proposal is already selected by ID. Some responses
                # also include the default index although no draft is supplied.
                item = {key: value for key, value in item.items() if key != 'selected_index'}
            elif (isinstance(item, dict) and item.get('action') == 'experiment'
                  and isinstance(item.get('candidate_id'), str)
                  and isinstance(item.get('candidates'), list) and len(item['candidates']) == 1
                  and item.get('selected_index') in (None, 0)):
                referenced_id = item['candidate_id']
                item = {**item, 'candidate_id': None, 'selected_index': 0}
            try:
                action = ResearchActionArtifact.model_validate(item)
                if len(action.candidates) > 1:
                    raise ValueError('Put each implementation in its own alternative')
            except ValueError as exc:
                detail = exc.errors()[0]['msg'] if isinstance(exc, ValidationError) else str(exc)
                rejected.append({'option_id': f'proposal-slot-{index}',
                                 'reason': detail[:240]})
                continue
            if referenced_id:
                referenced_draft_ids[len(accepted) + 1] = referenced_id
            accepted.append(action)
        if not accepted:
            return handler(raw)
        edited = {**raw, 'alternatives': accepted}
        if rejected and len(accepted) == 1:
            edited['only_viable_reason'] = 'One alternative survived schema validation.'
        slate = handler(edited)
        slate._rejected_alternatives = rejected
        slate._referenced_draft_ids = referenced_draft_ids
        return slate

    @model_validator(mode='after')
    def validate_alternatives(self) -> ResearchDecisionSlate:
        if len(self.alternatives) == 1 and not self.only_viable_reason:
            raise ValueError('One alternative requires an explanation of why others are not viable')
        if any(len(action.candidates) > 1 for action in self.alternatives):
            raise ValueError('Put competing implementations in separate alternatives')
        return self


class ResearchDecisionSelection(BaseModel):
    model_config = ConfigDict(extra='forbid')
    option_id: str = Field(min_length=1, max_length=50)
    reason: str = Field(min_length=1, max_length=1600)
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)
    skill_revision: ResearchRevision | None = Field(default=None,
        description='Optional scoped skill edit accompanying an enabled handoff')
