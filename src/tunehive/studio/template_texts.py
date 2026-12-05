"""Task template texts people read (``tunehive.core.templates``), listed for the
translation tool.

lupdate only extracts literal strings, so every title, summary, guide, example question
and not-found answer of the built-in templates appears here verbatim.
``text.template_text`` translates them at runtime with the same context. ``tests/studio``
checks that this list matches the templates; regenerate it with
``scripts/update_translations.py --sync-core`` after changing a template.
"""

from PySide6.QtCore import QT_TRANSLATE_NOOP

TEMPLATE_TEXTS = (
    QT_TRANSLATE_NOOP("TaskTemplate", "Course assistant"),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "Answers students' questions from the syllabus, lecture notes and lab handouts.",
    ),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "Add the syllabus, lecture notes, lab handouts and announcements. Answers explain in plain language and name the lecture or page, so students can read on. The assistant says so when the course material doesn't cover a question.",
    ),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "The course material doesn't cover this. Please ask the instructor or a teaching assistant.",
    ),
    QT_TRANSLATE_NOOP("TaskTemplate", "How is the final grade calculated?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "What does activation energy mean?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "Which safety rules apply in the lab?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "General Q&A over documents"),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "Answers questions from any set of documents and names the passages it used.",
    ),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "A good start when no other template fits. Add the documents the assistant should know. It answers only from them, names the passages it used and says so when they don't cover a question.",
    ),
    QT_TRANSLATE_NOOP("TaskTemplate", "I couldn't find the answer to this in the documents."),
    QT_TRANSLATE_NOOP("TaskTemplate", "Who approves purchase requests?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "How long is the warranty period?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "What is the deadline for the annual report?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "Maintenance manual assistant"),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "Answers technicians' questions from maintenance manuals, procedures and service bulletins.",
    ),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "Add the manuals, procedures and service bulletins of the equipment. Answers are short, give procedures as numbered steps, name the manual page and repeat the safety warnings that apply. Evaluation checks values such as torques, intervals and part numbers exactly.",
    ),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "The manuals don't cover this. Ask the maintenance supervisor before going ahead.",
    ),
    QT_TRANSLATE_NOOP("TaskTemplate", "How often is the compressor oil changed?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "Which torque is specified for the cylinder head bolts?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "What does fault code E04 mean, and how is it cleared?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "Security operations (SOC) assistant"),
    QT_TRANSLATE_NOOP(
        "TaskTemplate", "Helps analysts with the team's runbooks, playbooks and alert descriptions."
    ),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "Add incident response runbooks, playbooks, alert descriptions and escalation policies. Answers follow the runbook's steps and name their sources; when the documents don't cover a case, the assistant says so instead of guessing. Keep logs with personal data out of the documents unless your policy allows it.",
    ),
    QT_TRANSLATE_NOOP(
        "TaskTemplate",
        "The runbooks don't cover this. Escalate as your incident response policy says.",
    ),
    QT_TRANSLATE_NOOP(
        "TaskTemplate", "What are the first steps when a phishing email is reported?"
    ),
    QT_TRANSLATE_NOOP("TaskTemplate", "When is an incident raised to severity 1?"),
    QT_TRANSLATE_NOOP("TaskTemplate", "How is a compromised account contained?"),
)
