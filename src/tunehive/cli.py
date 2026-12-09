"""Command-line interface.

    tunehive init [DIR] [--name NAME]          create a project
    tunehive assistant create NAME [--template T]  create an assistant, from a task template
    tunehive assistant list                    list assistants
    tunehive assistant templates               list the task templates
    tunehive dataset preview FILE              check a JSONL, CSV or Parquet dataset
    tunehive dataset fetch ORG/NAME [--split S] download a Hugging Face dataset into data/
    tunehive knowledge add ASSISTANT FILE...   add PDF, Word or text documents, or logs
    tunehive knowledge list|index ASSISTANT    the documents; build the search index
    tunehive knowledge search ASSISTANT TEXT   find the passages that answer a question
    tunehive knowledge remove ASSISTANT DOC
    tunehive knowledge scan ASSISTANT [--profile P]  personal data in the documents
    tunehive knowledge mask ASSISTANT --profile P|--off  mask it in the passages
    tunehive check RECIPE                      estimate GPU memory before training
    tunehive train RECIPE --assistant ID       train a new run of an assistant
        [--remote [--worker NAME]]             ... on a team training server instead
        [--ssh HOST]                           ... on your own GPU server over SSH
    tunehive workers                           list the team's training servers
    tunehive remote status|follow|cancel RUN   a run on a training server (Hub or SSH)
    tunehive ssh hosts                         servers from your ~/.ssh/config
    tunehive ssh check HOST                    reach a server, show its GPU and Tunehive
    tunehive ssh setup HOST                    install this Tunehive on a server (needs uv)
    tunehive runs ASSISTANT                    list an assistant's runs
    tunehive evaluate ASSISTANT --run RUN --eval-set FILE
                                               score a run against your eval set
    tunehive evaluate ASSISTANT --documents-only --base MODEL --eval-set FILE
                                               score a base model answering from documents
    tunehive version create ASSISTANT --run RUN
                                               turn an evaluated run into a version
    tunehive version create ASSISTANT --documents-only [--base MODEL --eval-set FILE]
                                               a version without training: the base model
                                               answers only from the documents (evaluates
                                               first if --base and --eval-set are given)
    tunehive versions ASSISTANT                list an assistant's versions
    tunehive version submit ASSISTANT --version V
                                               send a version to the team's registry
    tunehive registry [list [ASSISTANT]]       the team's versions and their state
    tunehive registry approve|reject|publish ASSISTANT VERSION [--note TEXT]
    tunehive registry rollback ASSISTANT --to VERSION
    tunehive export ASSISTANT --version V --out DIR [--format merged|adapter]
                                               export a version for use elsewhere
    tunehive events [--run RUN]                show the local event log
    tunehive whoami [--set-name NAME]          show or change your display name
    tunehive hub connect URL                   connect to a team server (asks for the token)
    tunehive hub status | disconnect           show or remove the team server connection
    tunehive sync                              send this project's events to the team server

Commands find the project by searching from ``--project`` (default: the current
folder) upwards. ``tunehive train CONFIG`` without ``--assistant`` still accepts a
full config with ``assistant_id`` and ``output_dir``, for scripts.
"""

import argparse
import getpass
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TextIO

from pydantic import ValidationError

from tunehive.core.assistants.project import EVENT_LOG, Project
from tunehive.core.errors import TunehiveError, render_message
from tunehive.core.eventlog.store import EventLog
from tunehive.core.identity import load_or_create_identity, set_display_name
from tunehive.core.jobs.child import PROCESS_CRASHED
from tunehive.core.knowledge.base import DEFAULT_MIN_SCORE, NOT_FOUND_ANSWER
from tunehive.core.templates import (
    TaskTemplate,
    answer_instruction,
    latest_template,
    list_templates,
    resolve,
)
from tunehive.core.training.config import TrainingConfig
from tunehive.core.training.process import TrainingProcess
from tunehive.protocol.events import (
    AssistantCreated,
    DatasetLoaded,
    DatasetMasked,
    EvaluationDone,
    Event,
    FeedbackReceived,
    KnowledgeIndexed,
    QuestionsGenerated,
    TrainingCancelled,
    TrainingFailed,
    TrainingFinished,
    TrainingProgress,
    TrainingStarted,
    VersionApproved,
    VersionCreated,
    VersionPublished,
    VersionRejected,
    VersionRolledBack,
    VersionSubmitted,
)

LOG_FILE = "train.log"
if TYPE_CHECKING:
    from tunehive.core.knowledge.base import KnowledgeBase
    from tunehive.core.models.sources import ModelRef
    from tunehive.core.privacy.masking import MaskingProfile, ScanReport
    from tunehive.core.ssh.client import ServerCheck, SshServer
    from tunehive.core.sync.client import HubClient

EXIT_ERROR = 1
EXIT_BAD_INPUT = 2


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    args = _parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except TunehiveError as exc:
        print(exc.message, file=sys.stderr)
        return EXIT_ERROR


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tunehive")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Callable[[argparse.Namespace], int], help_text: str) -> Any:
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        return sub

    def project_option(sub: Any) -> None:
        sub.add_argument("--project", type=Path, default=Path("."), help="project folder")

    init = add("init", _init, "create a project")
    init.add_argument("folder", type=Path, nargs="?", default=Path("."))
    init.add_argument("--name", help="project name (default: the folder name)")

    assistant = commands.add_parser("assistant", help="manage assistants")
    assistant_commands = assistant.add_subparsers(dest="assistant_command", required=True)
    create = assistant_commands.add_parser("create", help="create an assistant")
    create.set_defaults(handler=_assistant_create)
    create.add_argument("name")
    create.add_argument("--id", dest="assistant_id", help="ID (default: from the name)")
    create.add_argument("--description", default="")
    create.add_argument(
        "--template",
        choices=[t.template_id for t in list_templates()],
        help="start from a task template (see: tunehive assistant templates)",
    )
    project_option(create)
    listing = assistant_commands.add_parser("list", help="list assistants")
    listing.set_defaults(handler=_assistant_list)
    project_option(listing)
    templates = assistant_commands.add_parser("templates", help="list the task templates")
    templates.set_defaults(handler=_assistant_templates)

    dataset = commands.add_parser("dataset", help="check or fetch datasets")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    preview = dataset_commands.add_parser("preview", help="check a dataset file")
    preview.set_defaults(handler=_dataset_preview)
    preview.add_argument("file", type=Path)
    fetch = dataset_commands.add_parser(
        "fetch", help="download a Hugging Face dataset into the project's data/ folder"
    )
    fetch.set_defaults(handler=_dataset_fetch)
    fetch.add_argument("repo_id", help="for example org/name")
    fetch.add_argument("--split", default="train")
    fetch.add_argument("--config", default=None, help="the dataset's subset, if it has several")
    fetch.add_argument("--revision", default=None, help="a commit or tag (default: latest)")
    project_option(fetch)

    knowledge = commands.add_parser("knowledge", help="an assistant's documents (RAG)")
    knowledge_commands = knowledge.add_subparsers(dest="knowledge_command", required=True)
    kadd = knowledge_commands.add_parser("add", help="add documents or logs")
    kadd.set_defaults(handler=_knowledge_add)
    kadd.add_argument("assistant_id")
    kadd.add_argument("files", type=Path, nargs="+")
    project_option(kadd)
    for name, handler, help_text in (
        ("list", _knowledge_list, "list the documents and the index state"),
    ):
        sub = knowledge_commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        sub.add_argument("assistant_id")
        project_option(sub)
    kindex = knowledge_commands.add_parser(
        "index", help="build the search index (embeds every passage)"
    )
    kindex.set_defaults(handler=_knowledge_index)
    kindex.add_argument("assistant_id")
    kindex.add_argument(
        "--not-found-answer",
        default=None,
        help="what the assistant answers when the documents don't cover a question "
        "(default: its task template's, else Tunehive's)",
    )
    kindex.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help=f"below this match score it says it doesn't know (default {DEFAULT_MIN_SCORE})",
    )
    project_option(kindex)
    kremove = knowledge_commands.add_parser("remove", help="remove a document")
    kremove.set_defaults(handler=_knowledge_remove)
    kremove.add_argument("assistant_id")
    kremove.add_argument("document", help="its file name or hash")
    project_option(kremove)
    kscan = knowledge_commands.add_parser(
        "scan", help="count personal data in the documents (changes nothing)"
    )
    kscan.set_defaults(handler=_knowledge_scan)
    kscan.add_argument("assistant_id")
    kscan.add_argument("--profile", help="a saved masking profile's name or a profile file")
    kscan.add_argument("--examples", type=int, default=3, help="examples to show per kind")
    project_option(kscan)
    kmask = knowledge_commands.add_parser(
        "mask", help="mask personal data in the passages from the next indexing on"
    )
    kmask.set_defaults(handler=_knowledge_mask)
    kmask.add_argument("assistant_id")
    kmask_choice = kmask.add_mutually_exclusive_group(required=True)
    kmask_choice.add_argument("--profile", help="a saved masking profile's name or a file")
    kmask_choice.add_argument("--off", action="store_true", help="stop masking the passages")
    project_option(kmask)
    questions = commands.add_parser(
        "questions", help="question and answer pairs written from the documents by a local model"
    )
    question_commands = questions.add_subparsers(dest="questions_command", required=True)
    qgen = question_commands.add_parser("generate", help="write pairs from the documents")
    qgen.set_defaults(handler=_questions_generate)
    qgen.add_argument("assistant_id")
    qgen.add_argument("--base", required=True, help="a local chat model: Hugging Face ID or folder")
    qgen.add_argument("--revision", default=None, help="the model's commit or tag")
    qgen.add_argument("--count", type=int, default=50, help="pairs to keep (default 50)")
    qgen.add_argument("--per-passage", type=int, default=3)
    qgen.add_argument(
        "--eval-share", type=float, default=0.2, help="share of passages for evaluation questions"
    )
    qgen.add_argument("--seed", type=int, default=0)
    qgen.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    qgen.add_argument("--batch-size", type=int, default=4)
    project_option(qgen)
    qlist = question_commands.add_parser("list", help="list an assistant's generations")
    qlist.set_defaults(handler=_questions_list)
    qlist.add_argument("assistant_id")
    project_option(qlist)
    qshow = question_commands.add_parser("show", help="print a generation's pairs")
    qshow.set_defaults(handler=_questions_show)
    qshow.add_argument("assistant_id")
    qshow.add_argument("generation_id", nargs="?", help="default: the latest")
    qshow.add_argument("--all", action="store_true", help="also the pairs the checks kept out")
    project_option(qshow)
    _add_privacy_commands(commands, project_option)
    ksearch = knowledge_commands.add_parser("search", help="find passages for a question")
    ksearch.set_defaults(handler=_knowledge_search)
    ksearch.add_argument("assistant_id")
    ksearch.add_argument("query")
    ksearch.add_argument("-k", type=int, default=5, help="how many passages")
    project_option(ksearch)

    check = add("check", _check, "estimate GPU memory for a recipe before training")
    check.add_argument("recipe", type=Path)

    train = add("train", _train, "fine-tune a new run of an assistant")
    train.add_argument("recipe", type=Path)
    train.add_argument("--assistant", dest="assistant_id", help="assistant to train")
    train.add_argument(
        "--remote", action="store_true", help="train on a team training server (via the Hub)"
    )
    train.add_argument("--worker", default=None, help="a specific training server (name or ID)")
    train.add_argument(
        "--ssh", metavar="HOST", default=None, help="train on your own server over SSH"
    )
    project_option(train)

    ssh = commands.add_parser("ssh", help="your own GPU servers, reached over SSH")
    ssh_commands = ssh.add_subparsers(dest="ssh_command", required=True)
    ssh_commands.add_parser("hosts", help="servers from ~/.ssh/config").set_defaults(
        handler=_ssh_hosts
    )
    for name, handler, help_text in (
        ("check", _ssh_check, "reach a server and show its GPU and Tunehive version"),
        ("setup", _ssh_setup, "install this Tunehive on a server (needs uv there)"),
    ):
        sub = ssh_commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        sub.add_argument("host")

    add("workers", _workers, "list the team's training servers")

    remote = commands.add_parser("remote", help="runs on a team training server")
    remote_commands = remote.add_subparsers(dest="remote_command", required=True)
    for name, handler, help_text in (
        ("status", _remote_status, "show where a remote run is"),
        ("follow", _remote_follow, "follow a remote run and fetch its result"),
        ("cancel", _remote_cancel, "cancel a remote run"),
    ):
        sub = remote_commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        sub.add_argument("run_id")
        project_option(sub)

    runs = add("runs", _runs, "list the runs of an assistant")
    runs.add_argument("assistant_id")
    project_option(runs)

    compare = add("compare", _compare, "compare the settings and results of runs")
    compare.add_argument("assistant_id")
    compare.add_argument("run_ids", nargs="+", metavar="RUN")
    compare.add_argument("--differences", action="store_true", help="only the settings that differ")
    project_option(compare)

    def evaluation_options(sub: Any, eval_set_required: bool) -> None:
        sub.add_argument(
            "--documents-only",
            action="store_true",
            help="a base model without training, answering only from the documents",
        )
        sub.add_argument("--base", default=None, help="base model: Hugging Face ID or a folder")
        sub.add_argument("--revision", default=None, help="the base model's commit or tag")
        sub.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
        sub.add_argument(
            "--eval-set", dest="eval_set", type=Path, required=eval_set_required, default=None
        )
        sub.add_argument("--max-new-tokens", type=int, default=256)
        sub.add_argument("--batch-size", type=int, default=8)
        sub.add_argument("--show", type=int, default=5, help="questions to show per change")

    evaluate = add(
        "evaluate", _evaluate, "score a run (or a base model with documents) on an eval set"
    )
    evaluate.add_argument("assistant_id")
    evaluate.add_argument("--run", dest="run_id", default=None)
    evaluation_options(evaluate, eval_set_required=True)
    project_option(evaluate)

    version = commands.add_parser("version", help="manage versions")
    version_commands = version.add_subparsers(dest="version_command", required=True)
    vcreate = version_commands.add_parser(
        "create", help="create a version from a run, or from the documents only"
    )
    vcreate.set_defaults(handler=_version_create)
    vcreate.add_argument("assistant_id")
    vcreate.add_argument("--run", dest="run_id", default=None)
    evaluation_options(vcreate, eval_set_required=False)
    project_option(vcreate)
    vsubmit = version_commands.add_parser("submit", help="send a version to the team registry")
    vsubmit.set_defaults(handler=_version_submit)
    vsubmit.add_argument("assistant_id")
    vsubmit.add_argument("--version", dest="version_id", required=True)
    project_option(vsubmit)

    registry = add("registry", _registry_show, "the team's registry of versions")
    registry.set_defaults(assistant_id=None)
    registry_actions = registry.add_subparsers(dest="registry_action")
    listing = registry_actions.add_parser("list", help="versions and their state")
    listing.set_defaults(handler=_registry_show)
    listing.add_argument("assistant_id", nargs="?", default=None)
    for name, help_text in (
        ("approve", "approve a submitted version (reviewers)"),
        ("reject", "reject a submitted version (reviewers)"),
        ("publish", "publish an approved version (reviewers)"),
    ):
        action = registry_actions.add_parser(name, help=help_text)
        action.set_defaults(handler=_registry_act)
        action.add_argument("assistant_id")
        action.add_argument("version_id")
        action.add_argument("--note", default=None, help="a short review note")
    rollback = registry_actions.add_parser("rollback", help="publish an earlier version again")
    rollback.set_defaults(handler=_registry_rollback)
    rollback.add_argument("assistant_id")
    rollback.add_argument("--to", dest="version_id", required=True)

    versions = add("versions", _versions, "list the versions of an assistant")
    versions.add_argument("assistant_id")
    project_option(versions)

    export = add("export", _export, "export a version as a merged model or an adapter")
    export.add_argument("assistant_id")
    export.add_argument("--version", dest="version_id", required=True)
    export.add_argument("--out", type=Path, required=True, help="new or empty folder")
    export.add_argument(
        "--format", dest="export_format", choices=["merged", "adapter"], default="merged"
    )
    export.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
        help="weights dtype of a merged model",
    )
    project_option(export)

    events = add("events", _events, "show events from the local event log")
    events.add_argument("--run", dest="run_id", default=None, help="only this run")
    project_option(events)

    whoami = add("whoami", _whoami, "show or change your display name")
    whoami.add_argument("--set-name", dest="name")

    hub = commands.add_parser("hub", help="connect to a team server (Tunehive Hub)")
    hub_commands = hub.add_subparsers(dest="hub_command", required=True)
    connect = hub_commands.add_parser("connect", help="save the Hub address and your token")
    connect.set_defaults(handler=_hub_connect)
    connect.add_argument("url", help="for example http://hub.example:8765")
    connect.add_argument(
        "--token-stdin",
        action="store_true",
        help="read the token from standard input instead of asking",
    )
    connect.add_argument(
        "--ca-bundle",
        type=Path,
        default=None,
        metavar="FILE",
        help="PEM file with your organization's CA, for a Hub whose https "
        "certificate it signed (copied next to the connection, never into a project)",
    )
    status = hub_commands.add_parser("status", help="show the connection and who is online")
    status.set_defaults(handler=_hub_status)
    disconnect = hub_commands.add_parser("disconnect", help="forget the Hub address and token")
    disconnect.set_defaults(handler=_hub_disconnect)

    sync = add("sync", _sync, "send this project's unsent events to the team server")
    project_option(sync)
    return parser


# --- project and assistants -----------------------------------------------------------


def _init(args: argparse.Namespace) -> int:
    folder: Path = args.folder.resolve()
    identity = load_or_create_identity()
    project = Project.init(folder, name=args.name or folder.name, actor=identity.user_id)
    print(f"Created project '{project.file.name}' in {project.root}")
    print('Next: tunehive assistant create "My assistant"')
    return 0


def _assistant_create(args: argparse.Namespace) -> int:
    project = Project.open(args.project)
    identity = load_or_create_identity()
    template = latest_template(args.template) if args.template else None
    with project.event_log() as log:
        assistant = project.create_assistant(
            args.name,
            actor=identity.user_id,
            sink=_print_and_store(log),
            description=args.description,
            assistant_id=args.assistant_id,
            template=template.ref if template else None,
        )
    if template is not None:
        print(f"Task template: {template.title} (version {template.version})")
        print(_template_advice(template))
        print(f"Add its documents with: tunehive knowledge add {assistant.assistant_id} FILE...")
    print(f"Train it with: tunehive train RECIPE --assistant {assistant.assistant_id}")
    return 0


def _template_advice(template: TaskTemplate) -> str:
    models = template.models
    return (
        f"  Base models of {models.min_params_b:g}B to {models.max_params_b:g}B parameters "
        f"suit it; start with the '{models.preset}' preset."
    )


def _assistant_templates(_args: argparse.Namespace) -> int:
    for template in list_templates():
        print(f"{template.template_id:<20} {template.title} (version {template.version})")
        print(f"  {template.summary}")
        print(_template_advice(template))
        if template.example_questions:
            print("  For example: " + " / ".join(template.example_questions))
    return 0


def _assistant_list(args: argparse.Namespace) -> int:
    project = Project.open(args.project)
    assistants = project.list_assistants()
    if not assistants:
        print('No assistants yet. Create one with: tunehive assistant create "Name"')
        return 0
    for assistant in assistants:
        runs = len(project.list_runs(assistant.assistant_id))
        label = "run" if runs == 1 else "runs"
        print(f"{assistant.assistant_id:<32} {assistant.name}  ({runs} {label})")
    return 0


def _runs(args: argparse.Namespace) -> int:
    project = Project.open(args.project)
    runs = project.list_runs(args.assistant_id)
    if not runs:
        print("No runs yet.")
        return 0
    for run in runs:
        started = f"{run.started_at:%Y-%m-%d %H:%M}" if run.started_at else "-"
        steps = f"{run.completed_steps}/{run.total_steps}" if run.total_steps else "-"
        loss = f"{run.final_loss:.4f}" if run.final_loss is not None else "-"
        print(
            f"{run.run_id}  {started}  {run.status:<9}  {run.method.upper():<5}  "
            f"{run.base_model}  steps {steps}  loss {loss}"
        )
    return 0


def _compare(args: argparse.Namespace) -> int:
    from tunehive.core.training.compare import compare_runs
    from tunehive.core.training.record import read_run_record

    project = Project.open(args.project)
    runs_dir = project.runs_dir(args.assistant_id)
    records = []
    for run_id in args.run_ids:
        try:
            records.append(read_run_record(runs_dir / run_id))
        except (OSError, ValueError):
            print(f"Run {run_id} has no run record (not finished?).", file=sys.stderr)
            return 1
    table = compare_runs(records, only_differences=args.differences)

    def cell(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.4g}"
        return "-" if value is None else str(value)

    width = max(len(row.name) for row in [*table.settings, *table.results]) + 2
    columns = [run_id[:12] for run_id in table.run_ids]
    print(" " * width + "  ".join(f"{c:<14}" for c in columns))
    for title, rows in (("Settings", table.settings), ("Results", table.results)):
        print(title)
        for row in rows:
            mark = "*" if row.differs else " "
            values = "  ".join(f"{cell(v):<14}" for v in row.values)
            print(f"{mark} {row.name:<{width - 2}}{values}")
    if not table.same_dataset:
        print(
            "Note: the runs used different dataset versions, so their validation losses are "
            "not comparable. Compare them with an eval set."
        )
    return 0


def _whoami(args: argparse.Namespace) -> int:
    identity = set_display_name(args.name) if args.name else load_or_create_identity()
    print(f"{identity.display_name} ({identity.user_id})")
    return 0


# --- datasets ---------------------------------------------------------------------------


def _dataset_preview(args: argparse.Namespace) -> int:
    from tunehive.core.datasets.preview import preview_dataset
    from tunehive.core.datasets.sources import read_provenance

    preview = preview_dataset(args.file)
    print(f"{preview.name}: {preview.num_rows} rows, {preview.format} format")
    print(f"Dataset version: {preview.version_id}")
    print(f"Training / validation: {preview.train_rows} / {preview.validation_rows}")
    if preview.dropped_duplicates:
        print(f"{preview.dropped_duplicates} duplicate rows will be skipped.")
    for warning in preview.warnings:
        print("Note: " + render_message(warning.key, warning.params))
    check = preview.personal_data
    if check is not None and check.total and not check.masked_copy:
        kinds = ", ".join(f"{kind} {count}" for kind, count in check.found.items())
        print(
            f"Looks like personal data: {kinds} (first {check.rows_checked} rows). "
            f"Check it with: tunehive privacy scan {args.file}"
        )
    provenance = read_provenance(args.file)
    if provenance is not None:
        revision = (provenance.revision or "latest")[:12]
        print(
            f"From Hugging Face: {provenance.repo_id} ({provenance.split}, {revision}), "
            f"license {provenance.license or 'unknown'}"
        )
    return 0


def _dataset_fetch(args: argparse.Namespace) -> int:
    from tunehive.core.datasets.sources import DATA_DIR, DatasetRef, fetch_dataset

    project = Project.open(args.project)
    try:
        ref = DatasetRef(
            source="hf",
            ref=args.repo_id,
            split=args.split,
            config=args.config,
            revision=args.revision,
        )
    except ValidationError:
        print("That split, subset or revision name can't be used.", file=sys.stderr)
        return EXIT_BAD_INPUT
    print(f"Downloading {args.repo_id} ({args.split}) from Hugging Face...", flush=True)
    path = fetch_dataset(ref, project.root / DATA_DIR)
    print(f"Saved to {path.relative_to(project.root).as_posix()}")
    print(f'Check it with: tunehive dataset preview "{_shown_path(path)}"')
    return 0


def _shown_path(path: Path) -> str:
    """Relative to the current folder when possible (shorter), else absolute."""
    import os

    try:
        return Path(os.path.relpath(path)).as_posix()
    except ValueError:  # another drive on Windows
        return str(path)


# --- knowledge (documents for RAG) ----------------------------------------------------


def _knowledge(project: Project, assistant_id: str) -> "KnowledgeBase":
    from tunehive.core.knowledge.base import KnowledgeBase, knowledge_folder

    project.get_assistant(assistant_id)
    return KnowledgeBase(knowledge_folder(project.assistant_dir(assistant_id)))


def _knowledge_add(args: argparse.Namespace) -> int:
    project = Project.open(args.project)
    base = _knowledge(project, args.assistant_id)
    identity = load_or_create_identity()
    failed = 0
    for path in args.files:

        def progress(done: int, total: int, name: str = path.name) -> None:
            end = "\n" if done == total else ""
            line = f"{name}: reading scanned pages (OCR) {done}/{total}"
            print("\r" + line, end=end, file=sys.stderr, flush=True)

        try:
            entry, new = base.add(path, identity.user_id, progress=progress)
        except TunehiveError as exc:
            print(f"{path.name}: {exc.message}", file=sys.stderr)
            failed += 1
            continue
        if new:
            scanned = f" ({len(entry.ocr.pages)} read with OCR)" if entry.ocr else ""
            print(f"Added {entry.name}: {entry.pages} pages{scanned}, {entry.chunks} passages")
        else:
            print(f"{path.name} is already there (as {entry.name}).")
    print(f"Index the documents with: tunehive knowledge index {args.assistant_id}")
    return EXIT_ERROR if failed else 0


def _knowledge_list(args: argparse.Namespace) -> int:
    project = Project.open(args.project)
    base = _knowledge(project, args.assistant_id)
    documents = base.documents()
    if not documents:
        print(f"No documents. Add some: tunehive knowledge add {args.assistant_id} FILE...")
        return 0
    for d in documents:
        scanned = f" ({len(d.ocr.pages)} with OCR)" if d.ocr else ""
        print(f"{d.sha256[:10]}  {d.name}  {d.kind}, {d.pages} pages{scanned}, {d.chunks} passages")
    masking = base.masking()
    if masking is not None:
        print(f"Personal data in the passages is masked with the profile '{masking.name}'.")
    info = base.index_info()
    if info is None:
        print("Not indexed yet.")
    elif base.is_current(info.embedding_model_id, info.embedding_model_revision):
        print(f"Indexed: {info.chunks} passages ({info.knowledge_version_id[:19]})")
    else:
        print("The index is out of date: index the documents again.")
    return 0


def _knowledge_remove(args: argparse.Namespace) -> int:
    project = Project.open(args.project)
    entry = _knowledge(project, args.assistant_id).remove(args.document)
    print(f"Removed {entry.name}. Index the documents again to update search.")
    return 0


def _knowledge_scan(args: argparse.Namespace) -> int:
    from tunehive.core.privacy.masking import MaskingProfile, load_profile

    project = Project.open(args.project)
    base = _knowledge(project, args.assistant_id)
    if not base.documents():
        raise TunehiveError("knowledge.no_documents")
    if args.profile:
        profile = load_profile(project, args.profile)
    else:
        profile = base.masking() or MaskingProfile(name="scan")
    report = base.scan(profile)
    print(f"{report.rows} passages scanned.")
    _print_scan(report, profile, args.examples, rows_word="passages", with_row=False)
    return 0


def _knowledge_mask(args: argparse.Namespace) -> int:
    from tunehive.core.privacy.masking import load_profile

    project = Project.open(args.project)
    base = _knowledge(project, args.assistant_id)
    if args.off:
        base.set_masking(None)
        print("The passages are no longer masked.")
    else:
        profile = load_profile(project, args.profile)
        base.set_masking(profile)
        acting = [f"{r.detector}: {r.action}" for r in profile.rules if r.action != "keep"]
        doing = ", ".join(acting) or "keeps everything"
        print(f"The passages will be masked with '{profile.name}' ({doing}).")
        print("The document copies stay as they were added.")
    print(f"Index the documents again: tunehive knowledge index {args.assistant_id}")
    return 0


def _knowledge_index(args: argparse.Namespace) -> int:
    from tunehive.core.evaluation.embeddings import TransformerEmbedder
    from tunehive.protocol.events import KnowledgeIndexedPayload

    project = Project.open(args.project)
    base = _knowledge(project, args.assistant_id)
    if not base.documents():
        raise TunehiveError("knowledge.no_documents")
    print("Loading the embedding model (downloaded once, about 470 MB)...", flush=True)
    embedder = TransformerEmbedder()

    def progress(done: int, total: int) -> None:
        print(f"\r{done}/{total} passages", end="", flush=True)

    template = resolve(project.get_assistant(args.assistant_id).template)
    info = base.build_index(
        embedder,
        embedder.model_id,
        embedder.revision,
        progress,
        min_score=args.min_score,
        not_found_answer=args.not_found_answer
        or (template.not_found_answer if template else NOT_FOUND_ANSWER),
        answer_instruction=answer_instruction(template.answer) if template else None,
    )
    print()
    identity = load_or_create_identity()
    with project.event_log() as log:
        log.record(
            KnowledgeIndexed(
                actor=identity.user_id,
                assistant_id=args.assistant_id,
                payload=KnowledgeIndexedPayload(
                    knowledge_version_id=info.knowledge_version_id,
                    documents=info.documents,
                    chunks=info.chunks,
                ),
            )
        )
    print(f"Indexed {info.documents} documents, {info.chunks} passages.")
    if info.masking_profile is not None:
        masked = ", ".join(f"{k} {n}" for k, n in (info.masked or {}).items()) or "nothing"
        print(
            f"Masked with '{info.masking_profile}': {masked}; "
            f"passages left out: {info.removed_passages or 0}."
        )
    print(f"Knowledge version: {info.knowledge_version_id}")
    return 0


def _knowledge_search(args: argparse.Namespace) -> int:
    from tunehive.core.evaluation.embeddings import TransformerEmbedder
    from tunehive.core.models.sources import ModelRef

    project = Project.open(args.project)
    base = _knowledge(project, args.assistant_id)
    index = base.open_index()
    info = index.info
    embedder = TransformerEmbedder(
        ModelRef(source="hf", ref=info.embedding_model_id, revision=info.embedding_model_revision)
    )
    if not base.is_current(info.embedding_model_id, info.embedding_model_revision):
        print("Note: documents changed since indexing; results may be out of date.")
    hits = index.search(embedder([args.query])[0], args.k)
    for rank, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        snippet = " ".join(chunk.text.split())
        snippet = snippet if len(snippet) <= 240 else snippet[:237] + "..."
        where = chunk.location if chunk.lines else f"page {chunk.page}"
        print(f"{rank}. {chunk.document_name}, {where}  (score {hit.score:.3f})")
        print(f"   {snippet}")
    return 0


# --- team server ----------------------------------------------------------------------


def _hub_connect(args: argparse.Namespace) -> int:
    from tunehive.core.sync.client import HubClient
    from tunehive.core.sync.connection import (
        HubConnection,
        ca_context,
        install_ca_bundle,
        save_connection,
    )

    ca_bundle: Path | None = args.ca_bundle
    if ca_bundle is not None:
        ca_context(ca_bundle)  # a plain message now, before asking for the token
    token = (
        sys.stdin.readline().strip()
        if args.token_stdin
        else getpass.getpass("Token (from your Hub admin): ").strip()
    )
    ca = str(ca_bundle.resolve()) if ca_bundle is not None else None
    try:
        connection = HubConnection(url=args.url, token=token, ca_bundle=ca)
    except ValidationError:
        print(
            "That is not a valid Hub address (http://... or https://...) and token.",
            file=sys.stderr,
        )
        return EXIT_BAD_INPUT
    with HubClient(connection) as client:
        me = client.me()  # fails with a plain message if the Hub or the token is wrong
    if ca_bundle is not None:
        installed = install_ca_bundle(ca_bundle)
        connection = connection.model_copy(update={"ca_bundle": str(installed)})
    save_connection(connection)
    print(f"Connected to {connection.url} as {me.display_name} ({me.user_id}).")
    if connection.url.startswith("http://") and not _is_local_url(connection.url):
        print("Warning: plain http; ask your admin for an https address.", file=sys.stderr)
    return 0


def _hub_status(args: argparse.Namespace) -> int:
    from tunehive.core.sync.client import HubClient
    from tunehive.core.sync.connection import load_connection

    connection = load_connection()
    if connection is None:
        print("Not connected to a team server. Use: tunehive hub connect URL")
        return 0
    print(f"Hub: {connection.url} (token {connection.masked_token()})")
    with HubClient(connection) as client:
        team = client.team()
    for member in team.members:
        state = "online" if member.online else "offline"
        line = f"  {member.display_name:<24} {state}"
        run = member.current_run
        if run is not None:
            step = f" {run.step}/{run.total_steps}" if run.step is not None else ""
            line += f"  training {run.assistant_id} #{run.run_id[:6]}{step}"
        print(line)
    return 0


def _hub_disconnect(args: argparse.Namespace) -> int:
    from tunehive.core.sync.connection import forget_connection

    forget_connection()
    print("Disconnected. Events stay in each project's local log.")
    return 0


def _sync(args: argparse.Namespace) -> int:
    from tunehive.core.sync.client import HubClient, flush
    from tunehive.core.sync.connection import load_connection

    connection = load_connection()
    if connection is None:
        raise TunehiveError("hub.not_configured")
    project = Project.open(args.project)
    with project.event_log() as log, HubClient(connection) as client:
        sent = flush(log, client)
    print(f"Sent {sent} events to {connection.url}." if sent else "Nothing to send.")
    return 0


def _is_local_url(url: str) -> bool:
    from urllib.parse import urlsplit

    host = urlsplit(url).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1")


# --- recipes, check and train ---------------------------------------------------------


def _read_recipe(path: Path) -> dict[str, Any] | None:
    try:
        recipe = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        print(f"Could not read the file '{path}'.", file=sys.stderr)
        return None
    except json.JSONDecodeError as exc:
        print(f"'{path}' is not valid JSON: {exc.msg} (line {exc.lineno}).", file=sys.stderr)
        return None
    if not isinstance(recipe, dict):
        print(f"'{path}' must contain a JSON object.", file=sys.stderr)
        return None
    return recipe


def _validate(build: Callable[[], TrainingConfig]) -> TrainingConfig | None:
    try:
        return build()
    except ValidationError as exc:
        print("The recipe is not valid:", file=sys.stderr)
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"]) or "(file)"
            print(f"  {where}: {error['msg']}", file=sys.stderr)
        return None


def _check(args: argparse.Namespace) -> int:
    recipe = _read_recipe(args.recipe)
    if recipe is None:
        return EXIT_BAD_INPUT
    # Only the model and memory settings matter here; fill in what a project would set.
    recipe.setdefault("assistant_id", "check")
    recipe.setdefault("output_dir", ".")
    model = recipe.get("model")
    if isinstance(model, dict) and model.get("source") == "local" and "ref" in model:
        ref = Path(str(model["ref"]))
        model["ref"] = str(ref if ref.is_absolute() else args.recipe.parent / ref)
    config = _validate(lambda: TrainingConfig.model_validate(recipe))
    if config is None:
        return EXIT_BAD_INPUT

    from tunehive.core.models.hardware import detect_hardware
    from tunehive.core.models.sources import resolve_model
    from tunehive.core.models.vram import estimate_training_memory, read_model_shape

    hardware = detect_hardware()
    shape = read_model_shape(resolve_model(config.model))
    estimate = estimate_training_memory(
        shape,
        method=config.method,
        lora_r=config.lora.r,
        batch_size=config.batch_size,
        max_length=config.max_length,
        gradient_checkpointing=config.gradient_checkpointing,
        hardware=hardware,
    )
    device = hardware.device_name or hardware.device.upper()
    print(f"Model: {shape.num_parameters / 1e9:.2f}B parameters, device: {device}")
    print(f"Estimated memory for {config.method.upper()} training (rough):")
    for label, value in [
        ("weights", estimate.weights_bytes),
        ("LoRA + optimizer", estimate.lora_bytes),
        ("activations", estimate.activations_bytes),
        ("logits", estimate.logits_bytes),
        ("CUDA overhead", estimate.overhead_bytes),
    ]:
        print(f"  {label:<18}{format_bytes(value):>10}")
    print(f"  {'total':<18}{format_bytes(estimate.total_bytes):>10}")
    _print_lengths(config, args.recipe.parent)
    if estimate.available_bytes is None:
        print("No CUDA GPU: memory use cannot be checked against a limit.")
        return 0
    available = format_bytes(estimate.available_bytes)
    messages = {
        "fits": f"Should fit in the {available} available.",
        "tight": f"Tight: close to the {available} available. It may run out of memory.",
        "too_large": (
            f"Likely too large for the {available} available. Try a smaller batch size, "
            "a shorter max_length, QLoRA or gradient checkpointing."
        ),
    }
    print(messages.get(estimate.verdict, ""))
    return 0 if estimate.verdict != "too_large" else EXIT_ERROR


def _print_lengths(config: TrainingConfig, recipe_dir: Path) -> None:
    """How many examples max_length cuts, counted with the model's tokenizer."""
    from tunehive.core.datasets.lengths import measure_dataset_lengths
    from tunehive.core.models.sources import resolve_model

    path = config.dataset_path
    path = path if path.is_absolute() else recipe_dir / path
    try:
        stats = measure_dataset_lengths(path, resolve_model(config.model), config.dataset_format)
    except TunehiveError as exc:
        print("Example lengths: not available (" + render_message(exc.key, exc.params) + ")")
        return
    limit = config.max_length
    cut, lost = stats.cut(limit), stats.answer_lost(limit)
    print(
        f"Example lengths in tokens: median {stats.percentile(0.5)}, "
        f"90% under {stats.percentile(0.9)}, longest {stats.totals[-1] if stats.totals else 0}"
    )
    if cut == 0:
        print(f"All {stats.count} examples fit in max_length {limit}.")
        return
    print(
        f"Warning: {cut} of {stats.count} examples ({100 * cut / stats.count:.0f}%) are longer "
        f"than max_length {limit}; the end of their answer is cut off in training."
    )
    if lost:
        print(f"In {lost} of them the prompt alone fills max_length: nothing left to learn.")
    print(f"max_length {stats.needed_for(0.95)} would keep 95% of the examples whole.")


def format_bytes(value: int) -> str:
    return f"{value / 1024**3:.2f} GiB"


def _train(args: argparse.Namespace) -> int:
    if (args.remote or args.ssh) and args.assistant_id is None:
        option = "--ssh" if args.ssh else "--remote"
        print(f"{option} needs --assistant: remote runs belong to a project.", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.remote and args.ssh:
        print("Choose either --remote or --ssh.", file=sys.stderr)
        return EXIT_BAD_INPUT
    recipe = _read_recipe(args.recipe)
    if recipe is None:
        return EXIT_BAD_INPUT

    if args.assistant_id is not None:
        project = Project.open(args.project)
        identity = load_or_create_identity()
        config = _validate(
            lambda: project.prepare_run(
                recipe,
                assistant_id=args.assistant_id,
                actor=identity.user_id,
                recipe_dir=args.recipe.resolve().parent,
            )
        )
        event_log_path = project.event_log_path
    else:
        config = _validate(lambda: TrainingConfig.model_validate(recipe))
        event_log_path = args.project / EVENT_LOG
    if config is None:
        return EXIT_BAD_INPUT
    if args.remote or args.ssh:
        if args.ssh:
            return _train_ssh(config, event_log_path, args.ssh)
        return _train_remote(config, event_log_path, args.worker)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = config.output_dir / LOG_FILE
    with (
        EventLog(event_log_path) as event_log,
        log_path.open("a", encoding="utf-8") as log_file,
    ):
        process = TrainingProcess(config, _print_and_store(event_log), LogWriter(log_file))
        print(f"Run {config.run_id}: logs in {log_path}", flush=True)
        process.start()
        code = _wait_with_cancel(process)
    _print_run_warnings(config.output_dir)
    return code


# --- remote training ------------------------------------------------------------------

FOLLOW_SECONDS = 3.0


def _hub() -> "HubClient":
    from tunehive.core.sync.client import HubClient
    from tunehive.core.sync.connection import load_connection

    connection = load_connection()
    if connection is None:
        raise TunehiveError("hub.not_configured")
    return HubClient(connection)


def _workers(args: argparse.Namespace) -> int:
    with _hub() as client:
        workers = client.workers()
    if not workers:
        print("No training servers. A Hub admin adds one with: tunehive-hub worker add NAME")
        return 0
    for w in workers:
        state = "online" if w.online else "offline"
        gpu = (w.hardware.device_name or w.hardware.device) if w.hardware else "-"
        busy = f", training job {w.running_job_id}" if w.running_job_id else ""
        print(f"{w.worker_id}  {w.name:<20} {state:<8} {gpu}{busy}, {w.queued_jobs} queued")
    return 0


def _train_remote(config: TrainingConfig, event_log_path: Path, worker: str | None) -> int:
    from tunehive.core.sync.remote import submit_run

    messages = {
        "hashing": "Checking the dataset...",
        "uploading": "Uploading the dataset to the team server...",
        "submitting": "Queueing the run...",
    }
    with _hub() as client:
        worker_id = _pick_worker(client, worker)
        submit_run(client, config, worker_id, lambda step: print(messages[step], flush=True))
        print(
            f"Run {config.run_id} is queued on the team server. Ctrl+C stops following; "
            "the run keeps going on the server.",
            flush=True,
        )
        return _follow(client, config.output_dir, event_log_path)


def _pick_worker(client: "HubClient", wanted: str | None) -> str | None:
    if wanted is None:
        if not client.workers():
            raise TunehiveError("job.no_worker")
        return None
    for w in client.workers():
        if wanted in (w.worker_id, w.name):
            return w.worker_id
    print(f"No training server named {wanted}. See: tunehive workers", file=sys.stderr)
    raise SystemExit(EXIT_BAD_INPUT)


def _follow(client: "HubClient", run_dir: Path, event_log_path: Path) -> int:
    from tunehive.core.sync.remote import fetch_result, is_terminal, pull_events

    state = None
    with EventLog(event_log_path) as log:
        try:
            while True:
                job, new = pull_events(client, run_dir, log)
                if job.state != state:
                    state = job.state
                    where = f" on {job.worker_name}" if job.worker_name else ""
                    print(f"Job {job.job_id}: {state}{where}", flush=True)
                for event in new:
                    print(format_event(event), flush=True)
                if is_terminal(job):
                    break
                time.sleep(FOLLOW_SECONDS)
        except KeyboardInterrupt:
            print(
                f"Stopped following. The run continues: tunehive remote follow {run_dir.name}",
                flush=True,
            )
            return 0
    if job.state == "finished":
        print("Downloading the result...", flush=True)
        fetch_result(client, job, run_dir)
        print(f"Result saved in {run_dir}")
        _print_run_warnings(run_dir)
        return 0
    if job.state == "failed":
        print(render_message(job.error_code or "training.unexpected_error"), file=sys.stderr)
        return EXIT_ERROR
    return 0


def _remote_run_dir(project: Project, run_id: str) -> Path:
    from tunehive.core.ssh.client import read_ssh_run
    from tunehive.core.sync.remote import read_remote

    for assistant in project.list_assistants():
        run_dir = project.runs_dir(assistant.assistant_id) / run_id
        if read_remote(run_dir) is not None or read_ssh_run(run_dir) is not None:
            return run_dir
    print(f"No remote run {run_id} in this project.", file=sys.stderr)
    raise SystemExit(EXIT_BAD_INPUT)


def _remote_status(args: argparse.Namespace) -> int:
    from tunehive.core.sync.remote import read_remote

    project = Project.open(args.project)
    run_dir = _remote_run_dir(project, args.run_id)
    remote = read_remote(run_dir)
    if remote is None:
        return _ssh_status(run_dir, project.event_log_path)
    with _hub() as client:
        job = client.job(remote.job_id)
    where = f" on {job.worker_name}" if job.worker_name else ""
    print(f"Run {args.run_id}: {job.state}{where} (job {job.job_id})")
    if job.progress is not None:
        p = job.progress
        loss = f", loss {p.loss:.4f}" if p.loss is not None else ""
        print(f"  step {p.step}/{p.total_steps}{loss}")
    if job.error_code:
        print(f"  {render_message(job.error_code)}")
    if job.state == "finished" and not remote.fetched:
        print(f"  Result not downloaded yet: tunehive remote follow {args.run_id}")
    return 0


def _remote_follow(args: argparse.Namespace) -> int:
    from tunehive.core.ssh.client import SshServer, read_ssh_run

    project = Project.open(args.project)
    run_dir = _remote_run_dir(project, args.run_id)
    ssh_run = read_ssh_run(run_dir)
    if ssh_run is not None:
        return _follow_ssh(SshServer(ssh_run.host), run_dir, project.event_log_path)
    with _hub() as client:
        return _follow(client, run_dir, project.event_log_path)


def _remote_cancel(args: argparse.Namespace) -> int:
    from tunehive.core.ssh.client import SshServer, cancel_ssh_run, read_ssh_run
    from tunehive.core.sync.remote import read_remote

    project = Project.open(args.project)
    run_dir = _remote_run_dir(project, args.run_id)
    remote = read_remote(run_dir)
    if remote is None:
        ssh_run = read_ssh_run(run_dir)
        assert ssh_run is not None
        cancel_ssh_run(SshServer(ssh_run.host), run_dir)
        print(f"Run {args.run_id} stops at its next step on {ssh_run.host}.")
        return 0
    with _hub() as client:
        job = client.cancel_job(remote.job_id)
    if job.state == "cancelled":
        print(f"Run {args.run_id} cancelled.")
    else:
        print(f"Run {args.run_id} stops at its next step.")
    return 0


# --- training on your own server over SSH -------------------------------------------------

SSH_WAIT_SECONDS = 20.0
SSH_RETRY_SECONDS = 15.0
SSH_RETRY_KEYS = frozenset({"ssh.unreachable", "ssh.timeout", "ssh.unknown_host"})


def _ssh_hosts(args: argparse.Namespace) -> int:
    from tunehive.core.ssh.hosts import list_hosts, ssh_dir

    hosts = list_hosts()
    if not hosts:
        print(f"No hosts in {ssh_dir() / 'config'}. Any user@server works too.")
        return 0
    for host in hosts:
        print(host)
    return 0


def _print_server(host: str, check: "ServerCheck") -> None:
    info = check.info
    hw = info.hardware
    gpu = hw.device_name or hw.device.upper()
    memory = f", {format_bytes(hw.total_memory_bytes)}" if hw.total_memory_bytes else ""
    print(f"{host}: Tunehive {info.tunehive_version} on {info.platform}")
    print(f"  Device: {gpu}{memory}")
    if info.free_disk_bytes is not None:
        print(f"  Free disk: {format_bytes(info.free_disk_bytes)}")
    if hw.device != "cuda":
        print("  No NVIDIA GPU: QLoRA can't run there, and LoRA will be slow.")
    if not check.same_build:
        print(f"  The server runs other code of this version. Update it: tunehive ssh setup {host}")


def _ssh_check(args: argparse.Namespace) -> int:
    from tunehive.core.ssh.client import SshServer

    server = SshServer(args.host)
    print(f"Connecting to {server.host}...", flush=True)
    _print_server(server.host, server.check())
    return 0


def _ssh_setup(args: argparse.Namespace) -> int:
    from tunehive.core.ssh.client import SshServer, install_on_server

    server = SshServer(args.host)
    messages = {
        "building": "Packaging this Tunehive...",
        "installing": (
            f"Installing it on {server.host} with uv (the first time, PyTorch and the other "
            "dependencies are downloaded there; this can take several minutes)..."
        ),
        "checking": "Checking the server...",
    }
    check = install_on_server(server, lambda step: print(messages[step], flush=True))
    _print_server(server.host, check)
    return 0


def _train_ssh(config: TrainingConfig, event_log_path: Path, host: str) -> int:
    from tunehive.core.ssh.client import SSH_FILE, SshServer, start_ssh_run

    server = SshServer(host)
    messages = {
        "checking": f"Connecting to {server.host}...",
        "hashing": "Checking the dataset...",
        "uploading": f"Sending the dataset to {server.host}...",
        "starting": "Starting the run...",
    }
    try:
        start_ssh_run(server, config, lambda step: print(messages[step], flush=True))
    except BaseException:
        if not (config.output_dir / SSH_FILE).is_file():
            shutil.rmtree(config.output_dir, ignore_errors=True)
        raise
    print(
        f"Run {config.run_id} is training on {server.host}. Ctrl+C stops following; "
        "the run keeps going on the server.",
        flush=True,
    )
    return _follow_ssh(server, config.output_dir, event_log_path)


def _follow_ssh(server: "SshServer", run_dir: Path, event_log_path: Path) -> int:
    from tunehive.core.ssh.client import clean_ssh_run, fetch_ssh_result, poll_ssh_run

    with EventLog(event_log_path) as log:
        try:
            while True:
                try:
                    poll = poll_ssh_run(server, run_dir, log, wait=SSH_WAIT_SECONDS)
                except TunehiveError as exc:
                    if exc.key not in SSH_RETRY_KEYS:
                        raise
                    print(f"{exc.message} Trying again...", file=sys.stderr, flush=True)
                    time.sleep(SSH_RETRY_SECONDS)
                    continue
                for event in poll.new:
                    print(format_event(event), flush=True)
                if poll.ended:
                    break
        except KeyboardInterrupt:
            print(
                f"Stopped following. The run continues on {server.host}: "
                f"tunehive remote follow {run_dir.name}",
                flush=True,
            )
            return 0
    run = poll.run
    if run.state == "finished":
        print(f"Downloading the result from {server.host}...", flush=True)
        fetch_ssh_result(server, run_dir)
        print(f"Result saved in {run_dir}")
        _print_run_warnings(run_dir)
        return 0
    if run.state == "cancelled":
        clean_ssh_run(server, run_dir.name)
        return 0
    print(render_message(run.error_code or "training.unexpected_error"), file=sys.stderr)
    return EXIT_ERROR


def _ssh_status(run_dir: Path, event_log_path: Path) -> int:
    from tunehive.core.ssh.client import SshServer, poll_ssh_run, read_ssh_run

    run = read_ssh_run(run_dir)
    assert run is not None
    with EventLog(event_log_path) as log:
        run = poll_ssh_run(SshServer(run.host), run_dir, log).run
    print(f"Run {run_dir.name}: {run.state} on {run.host}, step {run.last_step}")
    if run.error_code:
        print(f"  {render_message(run.error_code)}")
    if run.state == "finished" and not run.fetched:
        print(f"  Result not downloaded yet: tunehive remote follow {run_dir.name}")
    return 0


# --- the team registry ----------------------------------------------------------------


def _version_submit(args: argparse.Namespace) -> int:
    from tunehive.core.sync.registry import submit_version

    project = Project.open(args.project)
    with _hub() as client:
        version = submit_version(client, project, args.assistant_id, args.version_id)
    print(
        f"{args.assistant_id} {version.version_id} is {version.state} on the team server. "
        "A reviewer approves and publishes it."
    )
    return 0


def _registry_show(args: argparse.Namespace) -> int:
    with _hub() as client:
        if args.assistant_id is None:
            assistants = client.registry().assistants
        else:
            assistants = [client.registry_assistant(args.assistant_id)]
    if not assistants:
        print("The registry is empty. Submit a version: tunehive version submit ASSISTANT")
        return 0
    for assistant in assistants:
        published = assistant.published_version_id or "none"
        print(f"{assistant.name} ({assistant.assistant_id}), published: {published}")
        for v in assistant.versions:
            mark = "*" if v.version_id == assistant.published_version_id else " "
            review = f", reviewed by {v.reviewed_by}" if v.reviewed_by else ""
            own = " (self-approved)" if v.self_approved else ""
            kind = "documents only, " if v.kind == "documents" else ""
            print(
                f" {mark} {v.version_id:<5} {v.state:<11} {kind}{v.improved} improved, "
                f"{v.regressed} regressed, submitted by {v.submitted_by}{review}{own}"
            )
    return 0


def _registry_act(args: argparse.Namespace) -> int:
    action = args.registry_action
    with _hub() as client:
        if action == "publish":
            client.publish_version(args.assistant_id, args.version_id)
        else:
            client.review_version(
                args.assistant_id, args.version_id, approve=action == "approve", note=args.note
            )
    done = {"approve": "approved", "reject": "rejected", "publish": "published"}[action]
    print(f"{args.assistant_id} {args.version_id} {done}.")
    return 0


def _registry_rollback(args: argparse.Namespace) -> int:
    with _hub() as client:
        assistant = client.rollback(args.assistant_id, args.version_id)
    print(f"{assistant.name}: {assistant.published_version_id} is published again.")
    return 0


def _print_run_warnings(run_dir: Path) -> None:
    from tunehive.core.training.record import RUN_RECORD_FILE, read_run_record

    if not (run_dir / RUN_RECORD_FILE).is_file():
        return
    split = read_run_record(run_dir).split
    for warning in split.warnings if split else []:
        print(f"Warning: {render_message(warning.key, warning.params)}")


class _Cancellable[T](Protocol):
    """A job process: training, evaluation or question writing."""

    @property
    def running(self) -> bool: ...
    @property
    def cancel_requested(self) -> bool: ...
    def wait(self, timeout: float | None = None) -> T: ...
    def cancel(self, grace_seconds: float = 30.0) -> None: ...
    def kill(self) -> None: ...


def _wait_with_cancel[T](process: _Cancellable[T]) -> T:
    """Wait for a job. First Ctrl+C cancels gracefully, the second one kills."""
    while True:
        try:
            return process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            continue
        except KeyboardInterrupt:
            if process.running and not process.cancel_requested:
                print("Cancelling at the next step (Ctrl+C again to stop now)...", flush=True)
                process.cancel()
            else:
                print("Stopping now.", flush=True)
                process.kill()


class LogWriter:
    """Appends subprocess log lines to the run's log file."""

    def __init__(self, log_file: TextIO) -> None:
        self._file = log_file

    def __call__(self, line: str) -> None:
        self._file.write(line + "\n")
        self._file.flush()


# --- evaluation and versions ----------------------------------------------------------


# --- generated questions --------------------------------------------------------------


def _questions_generate(args: argparse.Namespace) -> int:
    from tunehive.core.synthetic.process import (
        LOG_FILE,
        QuestionJob,
        QuestionProcess,
        parse_progress,
    )
    from tunehive.core.synthetic.questions import template_settings
    from tunehive.core.synthetic.run import new_generation_id, read_generation

    project = Project.open(args.project)
    template = resolve(project.get_assistant(args.assistant_id).template)
    job = QuestionJob(
        project_root=project.root,
        assistant_id=args.assistant_id,
        generation_id=new_generation_id(),
        model=_model_ref(args.base, args.revision),
        device=args.device,
        actor=load_or_create_identity().user_id,
        settings=template_settings(
            template,
            count=args.count,
            per_passage=args.per_passage,
            eval_share=args.eval_share,
            seed=args.seed,
            batch_size=args.batch_size,
        ),
    )
    folder = job.folder(project)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Writing {args.count} question and answer pairs with {args.base}...", flush=True)

    with project.event_log() as log, (folder / LOG_FILE).open("a", encoding="utf-8") as log_file:
        write_log = LogWriter(log_file)

        def on_log(line: str) -> None:
            write_log(line)
            progress = parse_progress(line)
            if progress is not None:
                kept, wanted, asked, available = progress
                print(f"  {kept}/{wanted} pairs kept, {asked}/{available} passages", flush=True)

        process = QuestionProcess(job, _print_and_store(log), on_log)
        process.start()
        # mypy checks this against the _Cancellable protocol; Sonar misreads the generic
        # (it flags the same call for training on main).
        result = _wait_with_cancel(process)  # NOSONAR
    if result.status == "failed":
        print(render_message(result.error_code or PROCESS_CRASHED), file=sys.stderr)
        print(f"Details: {folder / LOG_FILE}", file=sys.stderr)
        return EXIT_ERROR
    if result.status == "cancelled":
        print(
            "Cancelled; the pairs written so far are kept."
            if any(folder.glob("*.jsonl"))
            else "Cancelled."
        )
        return EXIT_ERROR
    record, _ = read_generation(folder)
    if record.rejected:
        reasons = ", ".join(f"{count} {reason}" for reason, count in record.rejected.items())
        print(f"Kept out by the checks: {reasons}")
    print(f"Review them with: tunehive questions show {args.assistant_id} {job.generation_id}")
    return 0


def _questions_list(args: argparse.Namespace) -> int:
    from tunehive.core.synthetic.run import list_generations

    project = Project.open(args.project)
    project.get_assistant(args.assistant_id)
    records = list_generations(project, args.assistant_id)
    if not records:
        print("No generated questions yet.")
    for r in records:
        print(
            f"{r.generation_id}  {r.model.model_id}  {r.status}  "
            f"train {r.kept.get('train', 0)}, eval {r.kept.get('eval', 0)}, "
            f"kept out {sum(r.rejected.values())}"
        )
    return 0


def _questions_show(args: argparse.Namespace) -> int:
    from tunehive.core.synthetic.run import (
        GENERATION_ID,
        list_generations,
        questions_dir,
        read_generation,
    )

    project = Project.open(args.project)
    project.get_assistant(args.assistant_id)
    generation_id = args.generation_id
    if generation_id is None:
        records = list_generations(project, args.assistant_id)
        if not records:
            print("No generated questions yet.")
            return 0
        generation_id = records[0].generation_id
    folder = questions_dir(project, args.assistant_id) / generation_id
    if not GENERATION_ID.fullmatch(generation_id) or not folder.is_dir():
        raise TunehiveError("questions.not_found", generation_id=generation_id)
    _, candidates = read_generation(folder)
    for c in candidates:
        if c.rejected is not None and not args.all:
            continue
        mark = f"  [kept out: {c.rejected}]" if c.rejected else ""
        print(f"{c.id} [{c.split}] {c.document}, p. {c.page}{mark}")
        print(f"  Q: {c.question}")
        print(f"  A: {c.answer}")
    return 0


# --- personal data -------------------------------------------------------------------


def _add_privacy_commands(commands: Any, project_option: Callable[[Any], None]) -> None:
    privacy = commands.add_parser(
        "privacy", help="find and mask personal data, the way a masking profile says"
    )
    sub = privacy.add_subparsers(dest="privacy_command", required=True)
    scan = sub.add_parser("scan", help="count personal data in a dataset (changes nothing)")
    scan.set_defaults(handler=_privacy_scan)
    scan.add_argument("file", type=Path)
    scan.add_argument("--profile", help="a saved profile's name or a profile file")
    scan.add_argument("--examples", type=int, default=3, help="examples to show per kind")
    project_option(scan)
    save = sub.add_parser("profile", help="save a masking profile")
    save.set_defaults(handler=_privacy_profile)
    save.add_argument("name")
    save.add_argument("--mask", default="", help="kinds to mask, e.g. email,phone")
    save.add_argument("--remove", default="", help="kinds whose rows are left out")
    save.add_argument("--style", choices=["tag", "pseudonym", "partial"], default="tag")
    save.add_argument("--allow", action="append", default=[], help="a value never masked")
    save.add_argument("--column", action="append", default=None, help="only these columns")
    save.add_argument(
        "--words", action="append", default=[], help="NAME=FILE: a detector for a word list"
    )
    save.add_argument(
        "--pattern", action="append", default=[], help="NAME=REGEX: a detector for a pattern"
    )
    project_option(save)
    profiles = sub.add_parser("profiles", help="list the saved masking profiles")
    profiles.set_defaults(handler=_privacy_profiles)
    project_option(profiles)
    mask = sub.add_parser("mask", help="write a masked copy into the project's data folder")
    mask.set_defaults(handler=_privacy_mask)
    mask.add_argument("file", type=Path)
    mask.add_argument("--profile", required=True, help="a saved profile's name or a profile file")
    mask.add_argument("--assistant", default=None, help="record a dataset.masked event for it")
    project_option(mask)


def _split_kinds(value: str) -> list[str]:
    return [kind.strip() for kind in value.split(",") if kind.strip()]


def _named(value: str) -> tuple[str, str]:
    name, sep, rest = value.partition("=")
    if not sep or not name.strip():
        raise TunehiveError("privacy.bad_detector_name", name=value)
    return name.strip(), rest


def _privacy_profile(args: argparse.Namespace) -> int:
    from tunehive.core.privacy.masking import (
        CustomDetector,
        MaskingProfile,
        Rule,
        save_profile,
    )

    custom = [
        CustomDetector(name=name, words=Path(file).read_text("utf-8").splitlines())
        for name, file in map(_named, args.words)
    ]
    custom += [
        CustomDetector(name=name, pattern=regex) for name, regex in map(_named, args.pattern)
    ]
    rules = [Rule(detector=k, action="mask", style=args.style) for k in _split_kinds(args.mask)]
    rules += [Rule(detector=k, action="remove_row") for k in _split_kinds(args.remove)]
    profile = MaskingProfile(
        name=args.name, rules=rules, custom=custom, columns=args.column, allow=args.allow
    )
    path = save_profile(Project.open(args.project), profile)
    print(f"Saved the masking profile to {path}")
    return 0


def _privacy_profiles(args: argparse.Namespace) -> int:
    from tunehive.core.privacy.masking import list_profiles

    profiles = list_profiles(Project.open(args.project))
    if not profiles:
        print("No masking profiles yet. Save one with: tunehive privacy profile NAME --mask ...")
    for profile in profiles:
        acting = [f"{r.detector}: {r.action}" for r in profile.rules if r.action != "keep"]
        print(f"{profile.name}  ({', '.join(acting) or 'keeps everything'})")
    return 0


def _privacy_scan(args: argparse.Namespace) -> int:
    from tunehive.core.datasets.loading import read_rows
    from tunehive.core.privacy.masking import MaskingProfile, load_profile, scan_rows

    project = Project.open(args.project) if args.profile else None
    profile = load_profile(project, args.profile) if args.profile else MaskingProfile(name="scan")
    report = scan_rows(read_rows(args.file), profile)
    print(f"{report.rows} rows scanned.")
    _print_scan(report, profile, args.examples)
    return 0


def _print_scan(
    report: "ScanReport",
    profile: "MaskingProfile",
    examples: int,
    *,
    rows_word: str = "rows",
    with_row: bool = True,
) -> None:
    for scan in report.detectors:
        allowed = f", {scan.allowed} allowed" if scan.allowed else ""
        action = profile.rule(scan.detector).action
        print(
            f"{scan.detector}: {scan.found} found in {scan.rows} {rows_word}{allowed} -> {action}"
        )
        for example in scan.examples[:examples]:
            where = f"row {example.row + 1}, {example.field}" if with_row else example.field
            print(f"  {where}: …{example.before} [{example.value}] {example.after}…")


def _privacy_mask(args: argparse.Namespace) -> int:
    from tunehive.core.privacy.masking import load_profile, write_masked_copy

    project = Project.open(args.project)
    profile = load_profile(project, args.profile)
    identity = load_or_create_identity()
    if args.assistant is not None:
        project.get_assistant(args.assistant)
    with project.event_log() as log:
        record = write_masked_copy(
            project,
            args.file,
            profile,
            identity.user_id,
            assistant_id=args.assistant,
            sink=_print_and_store(log),
        )
    masked = ", ".join(f"{kind} {count}" for kind, count in record.masked.items()) or "nothing"
    print(f"Masked: {masked}. Rows left out: {record.removed_rows} of {record.rows_in}.")
    print(f"Wrote {project.root / 'data' / record.output_file} (the source file is unchanged).")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    if _evaluation_subject(args) is None:
        return EXIT_BAD_INPUT
    project = Project.open(args.project)
    project.get_assistant(args.assistant_id)
    if not _run_evaluation(project, args):
        return EXIT_ERROR
    if args.documents_only:
        print(
            f"Create a version with: tunehive version create {args.assistant_id} --documents-only"
        )
    else:
        print(
            f"Create a version with: tunehive version create {args.assistant_id} "
            f"--run {args.run_id}"
        )
    return 0


def _evaluation_subject(args: argparse.Namespace) -> str | None:
    """'run' or 'documents', or None (after printing why) if the options don't fit."""
    if args.documents_only:
        if args.run_id is not None:
            print("Use either --run or --documents-only, not both.", file=sys.stderr)
            return None
        if args.eval_set is not None and args.base is None:
            print("--documents-only with --eval-set needs --base MODEL.", file=sys.stderr)
            return None
        return "documents"
    if args.run_id is None:
        print("Give --run RUN, or --documents-only --base MODEL.", file=sys.stderr)
        return None
    if args.base is not None:
        print("--base is only for --documents-only; a run has its own.", file=sys.stderr)
        return None
    return "run"


def _model_ref(value: str, revision: str | None) -> "ModelRef":
    from tunehive.core.models.sources import ModelRef

    path = Path(value)
    if path.is_dir():
        return ModelRef(source="local", ref=str(path.resolve()), revision=revision)
    return ModelRef(source="hf", ref=value, revision=revision)


def _run_evaluation(project: Project, args: argparse.Namespace) -> bool:
    """Evaluate in a subprocess and print the summary; False if it didn't finish."""
    from tunehive.core.evaluation.evalset import load_eval_set
    from tunehive.core.evaluation.generation import GenerationSettings
    from tunehive.core.evaluation.process import LOG_FILE as EVAL_LOG
    from tunehive.core.evaluation.process import EvaluationJob, EvaluationProcess
    from tunehive.core.evaluation.run import REPORT_FILE, read_report

    identity = load_or_create_identity()
    eval_set = load_eval_set(args.eval_set)  # fail fast on a bad eval set
    documents_only = bool(args.documents_only)
    job = EvaluationJob(
        project_root=project.root,
        assistant_id=args.assistant_id,
        run_id=None if documents_only else args.run_id,
        base_model=_model_ref(args.base, args.revision) if documents_only else None,
        device=args.device,
        eval_set_path=args.eval_set.resolve(),
        actor=identity.user_id,
        settings=GenerationSettings(max_new_tokens=args.max_new_tokens, batch_size=args.batch_size),
    )
    subject = f"{args.base} with the documents" if documents_only else f"run {args.run_id}"
    print(f"Evaluating {subject} on {len(eval_set.items)} questions...", flush=True)
    folder = job.folder(project)
    folder.mkdir(parents=True, exist_ok=True)
    with (
        project.event_log() as log,
        (folder / EVAL_LOG).open("a", encoding="utf-8") as log_file,
    ):
        process = EvaluationProcess(job, _print_and_store(log), LogWriter(log_file))
        process.start()
        result = _wait_with_cancel(process)
    if result.status == "cancelled":
        print("Evaluation cancelled.")
        return False
    if result.status == "failed":
        print(render_message(result.error_code or PROCESS_CRASHED), file=sys.stderr)
        print(f"Details: {folder / EVAL_LOG}", file=sys.stderr)
        return False
    report = read_report(folder)
    assert report is not None

    summary = report.summary
    print()
    names = {"base": "no documents", "candidate": "documents"} if documents_only else {}
    for variant, values in summary.variants.items():
        parts = []
        if values.pass_rate is not None:
            parts.append(f"pass rate {values.pass_rate:.0%}")
        parts += [f"{check} {score:.3f}" for check, score in values.mean_scores.items()]
        print(f"  {names.get(variant, variant):<12} " + ", ".join(parts))
    for change in ("regressed", "improved"):
        changed = [item for item in report.items if item.change == change]
        for item in changed[: args.show]:
            print(f"  {change.upper():<9} {item.item_id}: {_shorten(item.prompt)}")
    if report.training_overlap:
        print(
            f"Warning: {report.training_overlap} eval questions also appear in the training "
            "data, so their scores are too optimistic."
        )
    print(f"Report: {folder / REPORT_FILE}")
    return True


def _version_create(args: argparse.Namespace) -> int:
    from tunehive.core.assistants.versions import create_documents_version, create_version

    subject = _evaluation_subject(args)
    if subject is None:
        return EXIT_BAD_INPUT
    project = Project.open(args.project)
    project.get_assistant(args.assistant_id)
    if subject == "run" and args.eval_set is not None:
        print("Evaluate a run with 'tunehive evaluate' first.", file=sys.stderr)
        return EXIT_BAD_INPUT
    if subject == "documents" and args.eval_set is not None and not _run_evaluation(project, args):
        return EXIT_ERROR
    identity = load_or_create_identity()
    with project.event_log() as log:
        if subject == "documents":
            version = create_documents_version(
                project, args.assistant_id, actor=identity.user_id, sink=_print_and_store(log)
            )
        else:
            version = create_version(
                project,
                args.assistant_id,
                args.run_id,
                actor=identity.user_id,
                sink=_print_and_store(log),
            )
    if version.kind == "documents":
        print(
            f"{version.version_id} answers only from the documents, with "
            f"{version.base_model.model_id} and no training."
        )
    return 0


def _versions(args: argparse.Namespace) -> int:
    from tunehive.core.assistants.versions import list_versions

    project = Project.open(args.project)
    versions = list_versions(project, args.assistant_id)
    if not versions:
        print("No versions yet.")
        return 0
    for v in versions:
        val = v.validation_metrics.get("val_loss")
        val_text = f"val loss {val:.4f}" if val is not None else "no validation"
        s = v.eval_summary
        source = f"run {v.run_id}" if v.run_id else "documents only"
        print(
            f"{v.version_id:<5} {v.created_at:%Y-%m-%d %H:%M}  {source}  "
            f"{v.base_model.model_id}  {val_text}  "
            f"vs {s.compared_with}: +{s.improved} / -{s.regressed} / ={s.unchanged}"
        )
    return 0


def _export(args: argparse.Namespace) -> int:
    from tunehive.core.export.export import export_version

    project = Project.open(args.project)
    identity = load_or_create_identity()
    kind = "merged model" if args.export_format == "merged" else "adapter"
    print(f"Exporting {args.assistant_id} {args.version_id} as a {kind}...", flush=True)
    record = export_version(
        project,
        args.assistant_id,
        args.version_id,
        args.out.resolve(),
        export_format=args.export_format,
        dtype=args.dtype,
        actor=identity.user_id,
    )
    size = sum((args.out / name).stat().st_size for name in record.files)
    print(f"Exported {len(record.files)} files ({format_bytes(size)}) to {args.out.resolve()}")
    return 0


def _shorten(text: str, limit: int = 70) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


# --- events ---------------------------------------------------------------------------


def _print_and_store(log: EventLog) -> Callable[[Event], None]:
    def sink(event: Event) -> None:
        log.append(event)
        print(format_event(event), flush=True)

    return sink


def _events(args: argparse.Namespace) -> int:
    try:
        path = Project.open(args.project).event_log_path
    except TunehiveError:
        path = args.project / EVENT_LOG
    if not path.exists():
        print("No events yet.")
        return 0
    with EventLog(path) as event_log:
        for event in event_log.events(args.run_id):
            print(f"{event.timestamp:%Y-%m-%d %H:%M:%S}  {format_event(event)}")
    return 0


def format_event(event: Event) -> str:
    """One human-readable line per event."""
    match event:
        case AssistantCreated(payload=p):
            return f"Assistant '{p.name}' created ({event.assistant_id})"
        case DatasetLoaded(payload=p):
            name = p.dataset_name or "dataset"
            return (
                f"Dataset '{name}' loaded: {p.num_rows} rows, {p.format} format "
                f"({p.dataset_version_id[:19]}...)"
            )
        case TrainingStarted(payload=p):
            return (
                f"Training {p.base_model_id} with {p.method.upper()} for {p.total_steps} steps "
                f"(run {event.run_id})"
            )
        case TrainingProgress(payload=p):
            parts = [f"step {p.step}/{p.total_steps}"]
            if p.loss is not None:
                parts.append(f"loss {p.loss:.4f}")
            if p.learning_rate is not None:
                parts.append(f"lr {p.learning_rate:.2e}")
            if p.eta_seconds is not None:
                parts.append(f"ETA {format_duration(p.eta_seconds)}")
            return "  ".join(parts)
        case TrainingFinished(payload=p):
            loss = f", final loss {p.final_loss:.4f}" if p.final_loss is not None else ""
            return f"Training finished in {format_duration(p.duration_seconds)}{loss}"
        case TrainingCancelled(payload=p):
            return f"Training cancelled at step {p.step}"
        case EvaluationDone(payload=p):
            if "val_loss" in p.metrics:
                at_step = f" at step {p.metrics['step']:.0f}" if "step" in p.metrics else ""
                return (
                    f"Validation loss {p.metrics['val_loss']:.4f} "
                    f"(perplexity {p.metrics.get('perplexity', float('nan')):.2f}){at_step}"
                )
            return (
                f"Evaluation done: {p.metrics.get('improved', 0):.0f} improved, "
                f"{p.metrics.get('regressed', 0):.0f} regressed, "
                f"{p.metrics.get('unchanged', 0):.0f} unchanged"
            )
        case VersionCreated():
            if event.run_id is None:
                return f"Version {event.version_id} created: base model with documents only"
            return f"Version {event.version_id} created from run {event.run_id}"
        case TrainingFailed(payload=p):
            return f"Training failed: {render_message(p.error_code)}"
        case VersionSubmitted():
            return f"Version {event.version_id} submitted for review"
        case VersionApproved(payload=p):
            own = " (by its submitter)" if p.self_approved else ""
            return f"Version {event.version_id} approved{own}"
        case VersionRejected():
            return f"Version {event.version_id} rejected"
        case VersionPublished(payload=p):
            before = f", replacing {p.previous_version_id}" if p.previous_version_id else ""
            return f"Version {event.version_id} published{before}"
        case VersionRolledBack(payload=p):
            return f"Rolled back from {p.from_version_id} to {event.version_id}"
        case KnowledgeIndexed(payload=p):
            return f"Knowledge indexed: {p.documents} documents, {p.chunks} passages"
        case DatasetMasked(payload=p):
            masked = sum(p.masked.values())
            removed = sum(p.removed_rows.values())
            return f"Dataset masked: {masked} values masked, {removed} of {p.rows_in} rows left out"
        case QuestionsGenerated(payload=p):
            return (
                f"Questions generated with {p.model_id}: {p.generated} written, "
                f"{p.kept_train} kept for training, {p.kept_eval} for evaluation"
            )
        case FeedbackReceived(payload=p):
            comment = " with a comment" if p.has_comment else ""
            return f"Answer of {event.version_id} rated {p.rating}{comment}"
        case _:
            return event.type


def format_duration(seconds: float) -> str:
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


if __name__ == "__main__":
    sys.exit(main())
