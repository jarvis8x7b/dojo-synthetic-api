from commons.types import CodeAnswer


def get_js_from_code_answer(answer: CodeAnswer) -> str:
    _, js_file = next(
        (i, file) for i, file in enumerate(answer.files) if file.filename == "index.js"
    )
    return js_file.content


def get_html_from_code_answer(answer: CodeAnswer) -> str:
    _, html_file = next(
        (i, file)
        for i, file in enumerate(answer.files)
        if file.filename == "index.html"
    )
    return html_file.content
