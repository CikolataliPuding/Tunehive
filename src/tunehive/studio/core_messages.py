"""Core messages (``tunehive.core.errors.MESSAGES``), listed for the translation tool.

lupdate only extracts literal strings, so every core message template appears here
verbatim. ``text.error_message`` translates them at runtime with the same context.
``tests/studio`` checks that this list matches ``MESSAGES``; regenerate it with
``scripts/update_translations.py --sync-core`` after changing core messages.
"""

from PySide6.QtCore import QT_TRANSLATE_NOOP

CORE_MESSAGES = (
    QT_TRANSLATE_NOOP("StudioText", "The dataset file could not be found."),
    QT_TRANSLATE_NOOP("StudioText", "The dataset file could not be read as UTF-8 text."),
    QT_TRANSLATE_NOOP("StudioText", "The dataset has no rows."),
    QT_TRANSLATE_NOOP("StudioText", "Line {line} of the dataset is not valid JSON."),
    QT_TRANSLATE_NOOP("StudioText", "Line {line} of the dataset is not a JSON object."),
    QT_TRANSLATE_NOOP(
        "StudioText", "Files ending in '{suffix}' can't be read. Use JSONL, CSV or Parquet."
    ),
    QT_TRANSLATE_NOOP("StudioText", "Line {line} of the CSV file has more cells than the header."),
    QT_TRANSLATE_NOOP("StudioText", "The Parquet file could not be read."),
    QT_TRANSLATE_NOOP("StudioText", "Columns were mapped to Tunehive's format: {mapping}."),
    QT_TRANSLATE_NOOP(
        "StudioText", "Hugging Face has no dataset '{repo_id}', or it needs access you don't have."
    ),
    QT_TRANSLATE_NOOP("StudioText", "The dataset has no split '{split}'."),
    QT_TRANSLATE_NOOP(
        "StudioText", "The dataset could not be downloaded from Hugging Face. Check the connection."
    ),
    QT_TRANSLATE_NOOP("StudioText", "The '{column}' column is missing or empty in {count} rows."),
    QT_TRANSLATE_NOOP(
        "StudioText", "The '{column}' column must be text, but it is not in {count} rows."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The 'messages' column must be a list of messages with a role (system, user or assistant) and text content, but it is not in {count} rows.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "{count} conversations have no assistant reply after a user message."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This model has no chat template, so it cannot be trained on chat data. Use a chat model or the instruction format.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The dataset has only {count} examples, too few for a validation split. Training without validation.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Only {count} validation examples (fewer than 50), so validation loss will be noisy.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{count} training examples ask the same question as a validation example and were left out of training.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{count} rows of the eval set are not valid (first: row {first}). Each row needs a prompt, a check type and what that check needs (a reference, pattern or keywords).",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The eval set uses these IDs more than once: {ids}."),
    QT_TRANSLATE_NOOP(
        "StudioText", "Run '{run_id}' has not finished successfully, so it cannot be evaluated."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Run '{run_id}' has no evaluation report yet. Run 'tunehive evaluate' first."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The evaluation of run '{run_id}' was compared with an older version. Evaluate it again before creating a version.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Evaluation failed because of an unexpected error. See the log file for details.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The background process stopped unexpectedly."),
    QT_TRANSLATE_NOOP("StudioText", "Run '{run_id}' is already version {version_id}."),
    QT_TRANSLATE_NOOP("StudioText", "There is no version '{version_id}' of this assistant."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The adapter of version {version_id} has changed since the version was created, so it cannot be exported.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The export folder is not empty. Choose a new or empty folder."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The computer ran out of memory while merging the model. Export the adapter instead, or close other programs and try again.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Export failed because of an unexpected error. See the log file for details."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The team server did not accept the token. Ask your Hub admin for a new one."
    ),
    QT_TRANSLATE_NOOP("StudioText", "Only a Hub admin can do this."),
    QT_TRANSLATE_NOOP("StudioText", "The team server has no such item."),
    QT_TRANSLATE_NOOP("StudioText", "The team server could not read the request."),
    QT_TRANSLATE_NOOP("StudioText", "The request is too large for the team server."),
    QT_TRANSLATE_NOOP(
        "StudioText", "The team server can't be reached. Events are kept here and sent later."
    ),
    QT_TRANSLATE_NOOP("StudioText", "The team server sent an unexpected response."),
    QT_TRANSLATE_NOOP("StudioText", "No team server is set up. Connect to one first."),
    QT_TRANSLATE_NOOP("StudioText", "The team server can't do that in the job's current state."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The team server is getting too many requests from you. Try again in a moment.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Your storage space on the team server is full. Ask your Hub admin for more space.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The team server's certificate could not be verified, so nothing was sent. Check the address, or ask your Hub admin for the server's CA certificate.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The CA certificate file can't be used. Choose the PEM file your Hub admin gave you.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The training server stopped responding, so the run was stopped."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Training on a server needs a model from Hugging Face; the server can't see folders on this computer.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Training on a server can't use a separate validation file yet. Use the automatic validation split.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The dataset file changed or was damaged during the upload."),
    QT_TRANSLATE_NOOP(
        "StudioText", "The team server sent a job this training server can't accept."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The training result from the server is damaged or incomplete."
    ),
    QT_TRANSLATE_NOOP("StudioText", "The server has no result for this run yet."),
    QT_TRANSLATE_NOOP("StudioText", "No training server is connected to the team server."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "8-bit optimizers need an NVIDIA GPU. Choose the default optimizer for this computer.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "FlashAttention 2 needs an NVIDIA GPU."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "FlashAttention 2 is not installed here. Choose the automatic attention setting, or install the flash-attn package.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "That server name can't be used. Use a Host from your SSH config or user@server.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The OpenSSH client (ssh) was not found on this computer. Install it first."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The server name {host} could not be found. Check that it is right."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The server {host} can't be reached. Check that it is on and on the network."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{host} did not accept the login. Tunehive uses your SSH keys and never asks for a password: check that 'ssh {host}' works in a terminal without one.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The host key of {host} is not known yet or has changed. Connect once in a terminal with 'ssh {host}' and check the key.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "{host} did not answer in time."),
    QT_TRANSLATE_NOOP(
        "StudioText", "A model file was damaged on the way to the server. Send it again."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The model did not arrive completely on the server. Send it again."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{host} could not download the model. Check that it can reach Hugging Face, or send the model from this computer.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This computer does not have the model either. Download it here first (choose it in the Base model step), or let the server download it.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Tunehive could not make its SSH key. See the log file for details."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Your SSH config already has a server named {host}. Pick another name."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "No terminal program was found to type the server's password in. Add the key by hand with ssh-copy-id.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Check the server's details: a name and user made of letters, digits, '.', '_' or '-', a host name or IP address, and a port between 1 and 65535.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Tunehive is not installed on {host}. Set it up from Studio or with 'tunehive ssh setup {host}'.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{host} has Tunehive {remote} and this computer has {local}. Update the server from Studio or with 'tunehive ssh setup {host}'.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{host} has no NVIDIA GPU that Tunehive can use, so QLoRA can't run there. Choose LoRA or another server.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "uv is not installed on {host}. Studio can install it there (from astral.sh, for your user only, no administrator rights) and then Tunehive.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Installing uv on {host} failed. Check that the server can reach the internet, or install uv there yourself (https://docs.astral.sh/uv/).",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{host} has neither curl nor wget to download uv. Install one of them there (for example: sudo apt install curl), then try again.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This Tunehive can't be copied to a server because it doesn't run from a source folder with uv. Install the same version on the server yourself.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Tunehive could not be packaged for the server. See the log file."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Installing Tunehive on {host} failed. See the log file for details."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Tunehive on {host} reported an error. See the log file for details."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This run's ID can't be used on a server. Use letters, digits, '-' and '_' only.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The server could not read the request."),
    QT_TRANSLATE_NOOP("StudioText", "The server already has a run with this ID."),
    QT_TRANSLATE_NOOP("StudioText", "The server has no files for this run."),
    QT_TRANSLATE_NOOP("StudioText", "The run is still training on the server."),
    QT_TRANSLATE_NOOP(
        "StudioText", "The dataset did not arrive on the server. Start the run again."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The dataset is too large to send to the server (4 GiB at most)."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The run stopped on the server without a result. The server may have restarted.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "Your role on the team server doesn't allow this."),
    QT_TRANSLATE_NOOP("StudioText", "The version package is damaged or incomplete."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The team server already has a different version with this ID for this assistant.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Another project already submitted an assistant with this ID to the team server.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "That can't be done to the version in its current state."),
    QT_TRANSLATE_NOOP("StudioText", "Someone else must approve a version you submitted."),
    QT_TRANSLATE_NOOP("StudioText", "No version of this assistant is published yet."),
    QT_TRANSLATE_NOOP("StudioText", "This version hasn't been submitted to the team server."),
    QT_TRANSLATE_NOOP(
        "StudioText", "This team server doesn't answer with assistants. An admin can turn it on."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "The assistant is answering other questions. Try again in a moment."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The assistant could not be started, or it stopped answering. Try again; an admin can check the Hub's serving log.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "Streamed answers are not supported yet."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Files ending in '{suffix}' can't be added. Use PDF, Word (.docx), a text file (.txt, .md) or a log (.log, .out, .jsonl).",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The document '{name}' could not be found."),
    QT_TRANSLATE_NOOP("StudioText", "The document '{name}' is larger than 200 MB."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The log '{name}' is larger than {limit} MB. Add the part you need (for example one day), or split it into smaller files.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The document '{name}' could not be read."),
    QT_TRANSLATE_NOOP(
        "StudioText", "The PDF '{name}' is password-protected. Remove the password first."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "No text could be found in the PDF '{name}'. If it is scanned, the scan may be too faint or blurry to read.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The PDF '{name}' has scanned pages. Reading them needs the free Tesseract OCR program with Turkish language data, which Tunehive does not download itself. On Windows, install Tesseract from the UB Mannheim installer and tick Turkish under the additional languages; on Linux, install the 'tesseract-ocr' and 'tesseract-ocr-tur' packages. Then add the document again. If Tesseract is installed somewhere else, set TUNEHIVE_TESSERACT to its path.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "TUNEHIVE_TESSERACT is set to '{path}', but the Tesseract program is not there.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The Tesseract program at '{path}' does not start. Reinstall it, then try again.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Tesseract is installed, but its language data for {languages} is missing. Add it (on Windows, run the Tesseract installer again and tick the language; on Linux, install the 'tesseract-ocr-<language>' package), then try again.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "TUNEHIVE_OCR_LANGUAGES must be Tesseract language codes joined with '+', like 'tur+eng', not '{languages}'.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Tesseract could not read page {page} of '{name}'. See the log file for details.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The document '{name}' has no text."),
    QT_TRANSLATE_NOOP("StudioText", "There is no document '{name}' in this assistant's knowledge."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This installation doesn't record which version it is. Install it once more with scripts/install-studio.ps1; from then on Studio can update itself.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The folder Studio was installed from is gone: {path}"),
    QT_TRANSLATE_NOOP("StudioText", "Git is needed to check for updates."),
    QT_TRANSLATE_NOOP(
        "StudioText", "Could not reach GitHub to check for updates. Try again later."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Git could not compare the versions in the folder Studio came from."
    ),
    QT_TRANSLATE_NOOP("StudioText", "Studio updates itself only on Windows for now."),
    QT_TRANSLATE_NOOP("StudioText", "Add documents to the assistant's knowledge first."),
    QT_TRANSLATE_NOOP("StudioText", "The documents are not indexed yet. Index them first."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The masking profile leaves out every passage, so there is nothing to index. Mask those values instead of leaving out the passages.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The search index is damaged. Index the documents again."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The documents have no passage of at least {min_chars} characters to write questions about.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Writing questions failed because of an unexpected error. See the log file for details.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "There are no generated questions '{generation_id}' for this assistant."
    ),
    QT_TRANSLATE_NOOP("StudioText", "Write both a question and an answer."),
    QT_TRANSLATE_NOOP("StudioText", "Approve some questions first: only approved ones are saved."),
    QT_TRANSLATE_NOOP("StudioText", "There is no labeling '{labeling_id}' in this project."),
    QT_TRANSLATE_NOOP("StudioText", "Choose the column that holds the texts to label."),
    QT_TRANSLATE_NOOP("StudioText", "The column '{column}' has no text to label."),
    QT_TRANSLATE_NOOP("StudioText", "There is no label '{label}' in this label set."),
    QT_TRANSLATE_NOOP("StudioText", "There is already a label '{label}'."),
    QT_TRANSLATE_NOOP("StudioText", "Write a name for the label."),
    QT_TRANSLATE_NOOP("StudioText", "A label can be at most {limit} characters long."),
    QT_TRANSLATE_NOOP("StudioText", "A label set can have at most {limit} labels."),
    QT_TRANSLATE_NOOP("StudioText", "Label some texts first: only labeled texts are saved."),
    QT_TRANSLATE_NOOP(
        "StudioText", "All labeled texts were held out for evaluation. Label more texts first."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "'{name}' can't be the name of a detector: use small letters, digits and _, starting with a letter, and not a built-in name.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "Give the detector '{name}' either a pattern or a word list."),
    QT_TRANSLATE_NOOP("StudioText", "The pattern of '{name}' is not a valid regular expression."),
    QT_TRANSLATE_NOOP("StudioText", "There is no detector '{name}'."),
    QT_TRANSLATE_NOOP(
        "StudioText", "'{tag}' can't be a tag: use letters, digits, _ and -, at most 30."
    ),
    QT_TRANSLATE_NOOP("StudioText", "There is no masking profile '{name}'."),
    QT_TRANSLATE_NOOP("StudioText", "There is no task template '{template_id}'."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This assistant uses version {version} of the task template '{template_id}', which this Tunehive doesn't have. Update Tunehive.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Save the fixed dataset as a new file; the original stays unchanged so earlier runs can still be traced to it.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The assistant's documents changed since they were indexed. Index them again first.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The assistant's documents changed after the evaluation. Evaluate again so the version is tested with the documents it will use.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Version {version_id} answers from the assistant's documents with the base model; it has no trained adapter.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Evaluate the base model with the assistant's documents before creating a documents-only version.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This evaluation is already version {version_id}. Evaluate again to make a new version.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This model has no chat template. Answering from documents without training needs a chat (instruct) model.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The base model could not be found."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "This model has no safetensors weights. Tunehive does not load pickle-based weight files, because they can run code.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The size of this model could not be read, so its memory use cannot be estimated.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "No Tunehive project found here. Run 'tunehive init' first."),
    QT_TRANSLATE_NOOP("StudioText", "There is already a Tunehive project in this folder."),
    QT_TRANSLATE_NOOP("StudioText", "There is no assistant '{assistant_id}' in this project."),
    QT_TRANSLATE_NOOP("StudioText", "An assistant with the ID '{assistant_id}' already exists."),
    QT_TRANSLATE_NOOP("StudioText", "'{field}' is set by the project. Remove it from the recipe."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The recipe is for a different assistant than '{assistant_id}'. Remove its 'assistant_id' or use the matching assistant.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "A run with the ID '{run_id}' already exists."),
    QT_TRANSLATE_NOOP("StudioText", "QLoRA needs an NVIDIA GPU with CUDA."),
    QT_TRANSLATE_NOOP("StudioText", "The selected device '{device}' is not available."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The device ran out of memory. Try a smaller batch size, a shorter maximum length or QLoRA.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The training process stopped unexpectedly."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Training failed because of an unexpected error. See the log file for details.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Only {rows} training examples, each seen {epochs} times: the model will likely learn them by heart instead of the task. Try about 3 epochs, or add more examples.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "A LoRA rank of {rank} gives the adapter room to memorize {rows} training examples. A rank of 8 to 16 is enough for this much data.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "A learning rate of {learning_rate} is high for LoRA: the loss may jump or diverge. {suggested} is a common choice.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "A learning rate of {learning_rate} is very low for LoRA: the model will barely change. {suggested} is a common choice.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The memory estimate is {percent}% of what the GPU can use, so training may run out of memory. QLoRA, a smaller batch or a shorter max length lowers it.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The memory estimate is {percent}% of what the GPU can use: training will likely run out of memory. Use QLoRA, a smaller batch or a shorter max length.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Validation loss has risen for {passes} validation passes ({rise}% above its lowest) while training loss kept falling: the model is memorizing the training data. It was best at about {epochs} epochs; train that long next time, or turn on early stopping.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Validation loss has risen for {passes} validation passes ({rise}% above its lowest) while training loss kept falling: the model is memorizing the training data. Train for fewer steps next time, or turn on early stopping.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{count} of {total} rows ({percent}%) repeat other rows and are skipped, so only {left} examples are left. Check how the file was exported or merged.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The checks kept out {percent}% of what {model} wrote (answers not in the passage, questions that need it, unreadable replies). A larger model usually writes better pairs, if the GPU has room for it.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{count} values in {rows} of the first {checked} rows look like personal data (e-mail addresses, phone numbers, ID numbers and the like). A model can learn and repeat them: check the dataset with Personal data… and mask what it should not learn.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "With {count} questions, each one is worth {points}% of the pass rate, so small differences between runs may be chance. 50 or more questions compare more reliably.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "The assistant has no documents and no training data yet."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The assistant has {documents} documents ({pages} pages, {passages} passages) it can answer from without any training.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "With the documents, the base model answered {improved} questions better and {regressed} worse than without them.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The documents did not make the base model's answers better: {improved} questions improved and {regressed} got worse.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The documents changed after the documents-only evaluation, so its results may no longer hold.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The answers need exact facts from the documents. Answering from the documents keeps them exact and up to date without training.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "The answers need a style, format or behavior. Fine-tuning teaches that; documents alone don't.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{share}% of the test questions check a format (JSON or a pattern), which fine-tuning teaches better than documents.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "There are {rows} training examples, enough to fine-tune."),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "There are only {rows} training examples; fine-tuning needs at least {minimum}.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Fine-tuning helped: the newest evaluated run answered {improved} questions better and {regressed} worse.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Fine-tuning has not helped yet: the newest evaluated run answered {improved} questions better and {regressed} worse.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Pass rate with the documents only: {documents}%. Pass rate of the newest fine-tuned run: {trained}%.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "Answering from documents needs no training, so try it first. Fine-tune later if the evaluation shows gaps in style or format.",
    ),
    QT_TRANSLATE_NOOP(
        "StudioText",
        "{train} approved question pairs can be used for training and {eval} for testing.",
    ),
    QT_TRANSLATE_NOOP("StudioText", "{count} generated question pairs are waiting for review."),
    QT_TRANSLATE_NOOP("StudioText", "Add the documents the assistant should answer from."),
    QT_TRANSLATE_NOOP("StudioText", "Add a dataset with examples of the answers you want."),
    QT_TRANSLATE_NOOP("StudioText", "Build the search index of the documents."),
    QT_TRANSLATE_NOOP(
        "StudioText", "Check the documents: they may not hold the answers to the test questions."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Review the generated question pairs and approve the good ones."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Write question pairs from the documents and approve them, or add a dataset."
    ),
    QT_TRANSLATE_NOOP(
        "StudioText", "Evaluate the base model with the documents to see how well it answers."
    ),
    QT_TRANSLATE_NOOP("StudioText", "Turn the documents-only evaluation into a version."),
    QT_TRANSLATE_NOOP("StudioText", "Submit the newest version for publishing."),
    QT_TRANSLATE_NOOP(
        "StudioText", "Choose a dataset for training: your own file or the approved question pairs."
    ),
    QT_TRANSLATE_NOOP("StudioText", "Pick a base model and start a training run."),
    QT_TRANSLATE_NOOP(
        "StudioText", "Evaluate the newest finished run to see if fine-tuning helps."
    ),
    QT_TRANSLATE_NOOP("StudioText", "Turn the evaluated run into a version."),
    QT_TRANSLATE_NOOP(
        "StudioText", "Improve the training data: more or better examples of the answers you want."
    ),
)
