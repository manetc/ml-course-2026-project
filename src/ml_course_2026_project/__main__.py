from fire import Fire

from ml_course_2026_project.webui import run_webui


def main():
    Fire({"webui": run_webui})
