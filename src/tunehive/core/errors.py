"""User-facing errors with translatable message keys.

Core code raises :class:`TunehiveError` with a message key and parameters. The
English default text lives in :data:`MESSAGES`; UIs may translate the key instead.
Full tracebacks belong in the log file, never in these messages.
"""

from collections.abc import Mapping

MESSAGES: Mapping[str, str] = {
    "dataset.file_not_found": "The dataset file could not be found.",
    "dataset.unreadable": "The dataset file could not be read as UTF-8 text.",
    "dataset.empty": "The dataset has no rows.",
    "dataset.invalid_json": "Line {line} of the dataset is not valid JSON.",
    "dataset.row_not_object": "Line {line} of the dataset is not a JSON object.",
    "dataset.unsupported_format": (
        "Files ending in '{suffix}' can't be read. Use JSONL, CSV or Parquet."
    ),
    "dataset.invalid_csv": "Line {line} of the CSV file has more cells than the header.",
    "dataset.unreadable_parquet": "The Parquet file could not be read.",
    "dataset.columns_mapped": "Columns were mapped to Tunehive's format: {mapping}.",
    "dataset.hf_not_found": (
        "Hugging Face has no dataset '{repo_id}', or it needs access you don't have."
    ),
    "dataset.hf_split_not_found": "The dataset has no split '{split}'.",
    "dataset.hf_unavailable": (
        "The dataset could not be downloaded from Hugging Face. Check the connection."
    ),
    "dataset.missing_column": "The '{column}' column is missing or empty in {count} rows.",
    "dataset.wrong_type": "The '{column}' column must be text, but it is not in {count} rows.",
    "dataset.messages_invalid": (
        "The 'messages' column must be a list of messages with a role (system, user or "
        "assistant) and text content, but it is not in {count} rows."
    ),
    "dataset.no_assistant_reply": (
        "{count} conversations have no assistant reply after a user message."
    ),
    "dataset.chat_needs_template": (
        "This model has no chat template, so it cannot be trained on chat data. Use a chat "
        "model or the instruction format."
    ),
    "validation.skipped_small": (
        "The dataset has only {count} examples, too few for a validation split. Training "
        "without validation."
    ),
    "validation.small": (
        "Only {count} validation examples (fewer than 50), so validation loss will be noisy."
    ),
    "validation.overlaps_training": (
        "{count} training examples ask the same question as a validation example and were "
        "left out of training."
    ),
    "evalset.invalid_rows": (
        "{count} rows of the eval set are not valid (first: row {first}). Each row needs a "
        "prompt, a check type and what that check needs (a reference, pattern or keywords)."
    ),
    "evalset.duplicate_ids": "The eval set uses these IDs more than once: {ids}.",
    "evaluation.run_not_finished": (
        "Run '{run_id}' has not finished successfully, so it cannot be evaluated."
    ),
    "evaluation.no_report": (
        "Run '{run_id}' has no evaluation report yet. Run 'tunehive evaluate' first."
    ),
    "evaluation.report_outdated": (
        "The evaluation of run '{run_id}' was compared with an older version. Evaluate it "
        "again before creating a version."
    ),
    "evaluation.unexpected_error": (
        "Evaluation failed because of an unexpected error. See the log file for details."
    ),
    "job.process_crashed": "The background process stopped unexpectedly.",
    "version.run_already_versioned": "Run '{run_id}' is already version {version_id}.",
    "version.not_found": "There is no version '{version_id}' of this assistant.",
    "export.adapter_changed": (
        "The adapter of version {version_id} has changed since the version was created, "
        "so it cannot be exported."
    ),
    "export.target_not_empty": "The export folder is not empty. Choose a new or empty folder.",
    "export.out_of_memory": (
        "The computer ran out of memory while merging the model. Export the adapter "
        "instead, or close other programs and try again."
    ),
    "export.unexpected_error": (
        "Export failed because of an unexpected error. See the log file for details."
    ),
    "hub.unauthorized": (
        "The team server did not accept the token. Ask your Hub admin for a new one."
    ),
    "hub.forbidden": "Only a Hub admin can do this.",
    "hub.not_found": "The team server has no such item.",
    "hub.invalid_request": "The team server could not read the request.",
    "hub.request_too_large": "The request is too large for the team server.",
    "hub.unreachable": "The team server can't be reached. Events are kept here and sent later.",
    "hub.unexpected_response": "The team server sent an unexpected response.",
    "hub.not_configured": "No team server is set up. Connect to one first.",
    "hub.conflict": "The team server can't do that in the job's current state.",
    "hub.rate_limited": (
        "The team server is getting too many requests from you. Try again in a moment."
    ),
    "hub.quota_exceeded": (
        "Your storage space on the team server is full. Ask your Hub admin for more space."
    ),
    "hub.certificate_invalid": (
        "The team server's certificate could not be verified, so nothing was sent. Check "
        "the address, or ask your Hub admin for the server's CA certificate."
    ),
    "hub.ca_bundle_invalid": (
        "The CA certificate file can't be used. Choose the PEM file your Hub admin gave you."
    ),
    "job.worker_lost": "The training server stopped responding, so the run was stopped.",
    "job.local_model": (
        "Training on a server needs a model from Hugging Face; the server can't see "
        "folders on this computer."
    ),
    "job.validation_file": (
        "Training on a server can't use a separate validation file yet. Use the "
        "automatic validation split."
    ),
    "job.dataset_mismatch": "The dataset file changed or was damaged during the upload.",
    "job.invalid_job": "The team server sent a job this training server can't accept.",
    "job.result_invalid": "The training result from the server is damaged or incomplete.",
    "job.result_missing": "The server has no result for this run yet.",
    "job.no_worker": "No training server is connected to the team server.",
    "training.optimizer_needs_cuda": (
        "8-bit optimizers need an NVIDIA GPU. Choose the default optimizer for this computer."
    ),
    "training.flash_attention_needs_cuda": "FlashAttention 2 needs an NVIDIA GPU.",
    "training.flash_attention_missing": (
        "FlashAttention 2 is not installed here. Choose the automatic attention setting, or "
        "install the flash-attn package."
    ),
    "ssh.invalid_host": (
        "That server name can't be used. Use a Host from your SSH config or user@server."
    ),
    "ssh.not_installed": (
        "The OpenSSH client (ssh) was not found on this computer. Install it first."
    ),
    "ssh.unknown_host": "The server name {host} could not be found. Check that it is right.",
    "ssh.unreachable": (
        "The server {host} can't be reached. Check that it is on and on the network."
    ),
    "ssh.auth_failed": (
        "{host} did not accept the login. Tunehive uses your SSH keys and never asks for a "
        "password: check that 'ssh {host}' works in a terminal without one."
    ),
    "ssh.host_key": (
        "The host key of {host} is not known yet or has changed. Connect once in a terminal "
        "with 'ssh {host}' and check the key."
    ),
    "ssh.timeout": "{host} did not answer in time.",
    "ssh.model_damaged": "A model file was damaged on the way to the server. Send it again.",
    "ssh.model_incomplete": "The model did not arrive completely on the server. Send it again.",
    "ssh.model_download_failed": (
        "{host} could not download the model. Check that it can reach Hugging Face, or send "
        "the model from this computer."
    ),
    "ssh.model_not_here": (
        "This computer does not have the model either. Download it here first (choose it in "
        "the Base model step), or let the server download it."
    ),
    "ssh.keygen_failed": "Tunehive could not make its SSH key. See the log file for details.",
    "ssh.name_taken": "Your SSH config already has a server named {host}. Pick another name.",
    "ssh.no_terminal": (
        "No terminal program was found to type the server's password in. Add the key by hand "
        "with ssh-copy-id."
    ),
    "ssh.invalid_server": (
        "Check the server's details: a name and user made of letters, digits, '.', '_' or "
        "'-', a host name or IP address, and a port between 1 and 65535."
    ),
    "ssh.tunehive_missing": (
        "Tunehive is not installed on {host}. Set it up from Studio or with "
        "'tunehive ssh setup {host}'."
    ),
    "ssh.version_mismatch": (
        "{host} has Tunehive {remote} and this computer has {local}. Update the server from "
        "Studio or with 'tunehive ssh setup {host}'."
    ),
    "ssh.no_gpu": (
        "{host} has no NVIDIA GPU that Tunehive can use, so QLoRA can't run there. Choose LoRA "
        "or another server."
    ),
    "ssh.uv_missing": (
        "uv is not installed on {host}. Studio can install it there (from astral.sh, "
        "for your user only, no administrator rights) and then Tunehive."
    ),
    "ssh.uv_install_failed": (
        "Installing uv on {host} failed. Check that the server can reach the internet, "
        "or install uv there yourself (https://docs.astral.sh/uv/)."
    ),
    "ssh.no_downloader": (
        "{host} has neither curl nor wget to download uv. Install one of them there "
        "(for example: sudo apt install curl), then try again."
    ),
    "ssh.no_source": (
        "This Tunehive can't be copied to a server because it doesn't run from a source "
        "folder with uv. Install the same version on the server yourself."
    ),
    "ssh.build_failed": "Tunehive could not be packaged for the server. See the log file.",
    "ssh.install_failed": "Installing Tunehive on {host} failed. See the log file for details.",
    "ssh.server_error": "Tunehive on {host} reported an error. See the log file for details.",
    "ssh.invalid_run": (
        "This run's ID can't be used on a server. Use letters, digits, '-' and '_' only."
    ),
    "ssh.invalid_request": "The server could not read the request.",
    "ssh.run_exists": "The server already has a run with this ID.",
    "ssh.run_not_found": "The server has no files for this run.",
    "ssh.run_active": "The run is still training on the server.",
    "ssh.dataset_missing": "The dataset did not arrive on the server. Start the run again.",
    "ssh.too_large": "The dataset is too large to send to the server (4 GiB at most).",
    "ssh.run_lost": (
        "The run stopped on the server without a result. The server may have restarted."
    ),
    "hub.role_required": "Your role on the team server doesn't allow this.",
    "registry.invalid_package": "The version package is damaged or incomplete.",
    "registry.version_exists": (
        "The team server already has a different version with this ID for this assistant."
    ),
    "registry.other_project": (
        "Another project already submitted an assistant with this ID to the team server."
    ),
    "registry.wrong_state": "That can't be done to the version in its current state.",
    "registry.own_version": "Someone else must approve a version you submitted.",
    "registry.nothing_published": "No version of this assistant is published yet.",
    "registry.not_submitted": "This version hasn't been submitted to the team server.",
    "serving.off": "This team server doesn't answer with assistants. An admin can turn it on.",
    "serving.busy": "The assistant is answering other questions. Try again in a moment.",
    "serving.unavailable": (
        "The assistant could not be started, or it stopped answering. Try again; an admin "
        "can check the Hub's serving log."
    ),
    "serving.no_stream": "Streamed answers are not supported yet.",
    "knowledge.unsupported_format": (
        "Files ending in '{suffix}' can't be added. Use PDF, Word (.docx), a text file "
        "(.txt, .md) or a log (.log, .out, .jsonl)."
    ),
    "knowledge.file_not_found": "The document '{name}' could not be found.",
    "knowledge.too_large": "The document '{name}' is larger than 200 MB.",
    "knowledge.log_too_large": (
        "The log '{name}' is larger than {limit} MB. Add the part you need (for example "
        "one day), or split it into smaller files."
    ),
    "knowledge.unreadable": "The document '{name}' could not be read.",
    "knowledge.encrypted_pdf": "The PDF '{name}' is password-protected. Remove the password first.",
    "knowledge.no_text_pdf": (
        "No text could be found in the PDF '{name}'. If it is scanned, the scan may be "
        "too faint or blurry to read."
    ),
    "knowledge.ocr_missing": (
        "The PDF '{name}' has scanned pages. Reading them needs the free Tesseract OCR "
        "program with Turkish language data, which Tunehive does not download itself. On "
        "Windows, install Tesseract from the UB Mannheim installer and tick Turkish under "
        "the additional languages; on Linux, install the 'tesseract-ocr' and "
        "'tesseract-ocr-tur' packages. Then add the document again. If Tesseract is "
        "installed somewhere else, set TUNEHIVE_TESSERACT to its path."
    ),
    "knowledge.ocr_not_found_at": (
        "TUNEHIVE_TESSERACT is set to '{path}', but the Tesseract program is not there."
    ),
    "knowledge.ocr_broken": (
        "The Tesseract program at '{path}' does not start. Reinstall it, then try again."
    ),
    "knowledge.ocr_language_missing": (
        "Tesseract is installed, but its language data for {languages} is missing. Add "
        "it (on Windows, run the Tesseract installer again and tick the language; on "
        "Linux, install the 'tesseract-ocr-<language>' package), then try again."
    ),
    "knowledge.ocr_bad_languages": (
        "TUNEHIVE_OCR_LANGUAGES must be Tesseract language codes joined with '+', "
        "like 'tur+eng', not '{languages}'."
    ),
    "knowledge.ocr_failed": (
        "Tesseract could not read page {page} of '{name}'. See the log file for details."
    ),
    "knowledge.empty": "The document '{name}' has no text.",
    "knowledge.document_not_found": "There is no document '{name}' in this assistant's knowledge.",
    # Updating an installed Studio (core/updates.py)
    "update.no_commit": (
        "This installation doesn't record which version it is. Install it once more with "
        "scripts/install-studio.ps1; from then on Studio can update itself."
    ),
    "update.no_checkout": "The folder Studio was installed from is gone: {path}",
    "update.no_git": "Git is needed to check for updates.",
    "update.fetch_failed": "Could not reach GitHub to check for updates. Try again later.",
    "update.git_failed": "Git could not compare the versions in the folder Studio came from.",
    "update.windows_only": "Studio updates itself only on Windows for now.",
    "knowledge.no_documents": "Add documents to the assistant's knowledge first.",
    "knowledge.no_index": "The documents are not indexed yet. Index them first.",
    "knowledge.all_passages_removed": (
        "The masking profile leaves out every passage, so there is nothing to index. "
        "Mask those values instead of leaving out the passages."
    ),
    "knowledge.index_damaged": "The search index is damaged. Index the documents again.",
    "questions.no_passages": (
        "The documents have no passage of at least {min_chars} characters to write questions about."
    ),
    "questions.unexpected_error": (
        "Writing questions failed because of an unexpected error. See the log file for details."
    ),
    "questions.not_found": "There are no generated questions '{generation_id}' for this assistant.",
    "questions.empty_pair": "Write both a question and an answer.",
    "questions.none_approved": "Approve some questions first: only approved ones are saved.",
    "labeling.not_found": "There is no labeling '{labeling_id}' in this project.",
    "labeling.no_text_column": "Choose the column that holds the texts to label.",
    "labeling.no_texts": "The column '{column}' has no text to label.",
    "labeling.unknown_label": "There is no label '{label}' in this label set.",
    "labeling.label_exists": "There is already a label '{label}'.",
    "labeling.empty_label": "Write a name for the label.",
    "labeling.label_too_long": "A label can be at most {limit} characters long.",
    "labeling.too_many_labels": "A label set can have at most {limit} labels.",
    "labeling.nothing_labeled": "Label some texts first: only labeled texts are saved.",
    "labeling.nothing_to_train": (
        "All labeled texts were held out for evaluation. Label more texts first."
    ),
    "privacy.bad_detector_name": (
        "'{name}' can't be the name of a detector: use small letters, digits and _, "
        "starting with a letter, and not a built-in name."
    ),
    "privacy.pattern_or_words": "Give the detector '{name}' either a pattern or a word list.",
    "privacy.bad_pattern": "The pattern of '{name}' is not a valid regular expression.",
    "privacy.unknown_detector": "There is no detector '{name}'.",
    "privacy.bad_tag": "'{tag}' can't be a tag: use letters, digits, _ and -, at most 30.",
    "privacy.profile_not_found": "There is no masking profile '{name}'.",
    "template.unknown": "There is no task template '{template_id}'.",
    "template.not_found": (
        "This assistant uses version {version} of the task template '{template_id}', which "
        "this Tunehive doesn't have. Update Tunehive."
    ),
    "editor.same_file": (
        "Save the fixed dataset as a new file; the original stays unchanged so earlier "
        "runs can still be traced to it."
    ),
    "knowledge.index_outdated": (
        "The assistant's documents changed since they were indexed. Index them again first."
    ),
    "version.knowledge_changed": (
        "The assistant's documents changed after the evaluation. Evaluate again so the "
        "version is tested with the documents it will use."
    ),
    "version.no_adapter": (
        "Version {version_id} answers from the assistant's documents with the base model; "
        "it has no trained adapter."
    ),
    "version.no_documents_evaluation": (
        "Evaluate the base model with the assistant's documents before creating a "
        "documents-only version."
    ),
    "version.evaluation_already_versioned": (
        "This evaluation is already version {version_id}. Evaluate again to make a new version."
    ),
    "evaluation.needs_chat_model": (
        "This model has no chat template. Answering from documents without training needs "
        "a chat (instruct) model."
    ),
    "model.not_found": "The base model could not be found.",
    "model.no_safetensors": (
        "This model has no safetensors weights. Tunehive does not load pickle-based "
        "weight files, because they can run code."
    ),
    "model.shape_unavailable": (
        "The size of this model could not be read, so its memory use cannot be estimated."
    ),
    "project.not_found": "No Tunehive project found here. Run 'tunehive init' first.",
    "project.already_exists": "There is already a Tunehive project in this folder.",
    "assistant.not_found": "There is no assistant '{assistant_id}' in this project.",
    "assistant.already_exists": "An assistant with the ID '{assistant_id}' already exists.",
    "run.managed_field": "'{field}' is set by the project. Remove it from the recipe.",
    "run.assistant_mismatch": (
        "The recipe is for a different assistant than '{assistant_id}'. Remove its "
        "'assistant_id' or use the matching assistant."
    ),
    "run.already_exists": "A run with the ID '{run_id}' already exists.",
    "training.qlora_needs_cuda": "QLoRA needs an NVIDIA GPU with CUDA.",
    "training.device_unavailable": "The selected device '{device}' is not available.",
    "training.out_of_memory": (
        "The device ran out of memory. Try a smaller batch size, a shorter maximum length or QLoRA."
    ),
    "training.process_crashed": "The training process stopped unexpectedly.",
    "training.unexpected_error": (
        "Training failed because of an unexpected error. See the log file for details."
    ),
    "advice.few_rows_many_epochs": (
        "Only {rows} training examples, each seen {epochs} times: the model will likely "
        "learn them by heart instead of the task. Try about 3 epochs, or add more examples."
    ),
    "advice.few_rows_large_rank": (
        "A LoRA rank of {rank} gives the adapter room to memorize {rows} training examples. "
        "A rank of 8 to 16 is enough for this much data."
    ),
    "advice.learning_rate_high": (
        "A learning rate of {learning_rate} is high for LoRA: the loss may jump or diverge. "
        "{suggested} is a common choice."
    ),
    "advice.learning_rate_low": (
        "A learning rate of {learning_rate} is very low for LoRA: the model will barely "
        "change. {suggested} is a common choice."
    ),
    "advice.memory_tight": (
        "The memory estimate is {percent}% of what the GPU can use, so training may run out "
        "of memory. QLoRA, a smaller batch or a shorter max length lowers it."
    ),
    "advice.memory_too_large": (
        "The memory estimate is {percent}% of what the GPU can use: training will likely run "
        "out of memory. Use QLoRA, a smaller batch or a shorter max length."
    ),
    "advice.overfitting_epochs": (
        "Validation loss has risen for {passes} validation passes ({rise}% above its lowest) "
        "while training loss kept falling: the model is memorizing the training data. It "
        "was best at about {epochs} epochs; train that long next time, or turn on early "
        "stopping."
    ),
    "advice.overfitting": (
        "Validation loss has risen for {passes} validation passes ({rise}% above its lowest) "
        "while training loss kept falling: the model is memorizing the training data. "
        "Train for fewer steps next time, or turn on early stopping."
    ),
    "advice.many_duplicates": (
        "{count} of {total} rows ({percent}%) repeat other rows and are skipped, so only "
        "{left} examples are left. Check how the file was exported or merged."
    ),
    "advice.weak_question_model": (
        "The checks kept out {percent}% of what {model} wrote (answers not in the passage, "
        "questions that need it, unreadable replies). A larger model usually writes better "
        "pairs, if the GPU has room for it."
    ),
    "advice.personal_data": (
        "{count} values in {rows} of the first {checked} rows look like personal data "
        "(e-mail addresses, phone numbers, ID numbers and the like). A model can learn "
        "and repeat them: check the dataset with Personal data… and mask what it should "
        "not learn."
    ),
    "advice.small_eval_set": (
        "With {count} questions, each one is worth {points}% of the pass rate, so small "
        "differences between runs may be chance. 50 or more questions compare more reliably."
    ),
    # Advice on documents only vs fine-tuning (core/advice/approach.py)
    "approach.nothing_yet": "The assistant has no documents and no training data yet.",
    "approach.has_documents": (
        "The assistant has {documents} documents ({pages} pages, {passages} passages) it "
        "can answer from without any training."
    ),
    "approach.documents_helped": (
        "With the documents, the base model answered {improved} questions better and "
        "{regressed} worse than without them."
    ),
    "approach.documents_did_not_help": (
        "The documents did not make the base model's answers better: {improved} questions "
        "improved and {regressed} got worse."
    ),
    "approach.documents_eval_outdated": (
        "The documents changed after the documents-only evaluation, so its results may no "
        "longer hold."
    ),
    "approach.goal_facts": (
        "The answers need exact facts from the documents. Answering from the documents "
        "keeps them exact and up to date without training."
    ),
    "approach.goal_style": (
        "The answers need a style, format or behavior. Fine-tuning teaches that; documents "
        "alone don't."
    ),
    "approach.format_checks": (
        "{share}% of the test questions check a format (JSON or a pattern), which "
        "fine-tuning teaches better than documents."
    ),
    "approach.has_training_data": "There are {rows} training examples, enough to fine-tune.",
    "approach.small_training_data": (
        "There are only {rows} training examples; fine-tuning needs at least {minimum}."
    ),
    "approach.training_helped": (
        "Fine-tuning helped: the newest evaluated run answered {improved} questions better "
        "and {regressed} worse."
    ),
    "approach.training_did_not_help": (
        "Fine-tuning has not helped yet: the newest evaluated run answered {improved} "
        "questions better and {regressed} worse."
    ),
    "approach.pass_rates": (
        "Pass rate with the documents only: {documents}%. Pass rate of the newest "
        "fine-tuned run: {trained}%."
    ),
    "approach.start_with_documents": (
        "Answering from documents needs no training, so try it first. Fine-tune later if "
        "the evaluation shows gaps in style or format."
    ),
    "approach.approved_questions": (
        "{train} approved question pairs can be used for training and {eval} for testing."
    ),
    "approach.pending_questions": "{count} generated question pairs are waiting for review.",
    "approach.next.add_documents": "Add the documents the assistant should answer from.",
    "approach.next.add_data": "Add a dataset with examples of the answers you want.",
    "approach.next.build_index": "Build the search index of the documents.",
    "approach.next.check_documents": (
        "Check the documents: they may not hold the answers to the test questions."
    ),
    "approach.next.review_questions": (
        "Review the generated question pairs and approve the good ones."
    ),
    "approach.next.training_pairs": (
        "Write question pairs from the documents and approve them, or add a dataset."
    ),
    "approach.next.evaluate_documents": (
        "Evaluate the base model with the documents to see how well it answers."
    ),
    "approach.next.create_documents_version": (
        "Turn the documents-only evaluation into a version."
    ),
    "approach.next.publish": "Submit the newest version for publishing.",
    "approach.next.choose_dataset": (
        "Choose a dataset for training: your own file or the approved question pairs."
    ),
    "approach.next.train": "Pick a base model and start a training run.",
    "approach.next.evaluate_run": "Evaluate the newest finished run to see if fine-tuning helps.",
    "approach.next.create_version": "Turn the evaluated run into a version.",
    "approach.next.improve_data": (
        "Improve the training data: more or better examples of the answers you want."
    ),
}


def render_message(key: str, params: Mapping[str, object] | None = None) -> str:
    """Return the English text for ``key``, falling back to the key itself."""
    template = MESSAGES.get(key)
    if template is None:
        return key
    try:
        return template.format(**(params or {}))
    except (KeyError, IndexError):
        return template


class TunehiveError(Exception):
    """An error that can be shown to the user in plain language."""

    def __init__(self, key: str, **params: object) -> None:
        self.key = key
        self.params: dict[str, object] = dict(params)
        super().__init__(self.message)

    @property
    def message(self) -> str:
        return render_message(self.key, self.params)
