"""
linter.py:
  - enables use of ESLint library to lint input javascript code
  - will lint according to the rules specified in eslint.config.mjs
  - used in synthetic.py to trigger LLM queries to fix syntax errors when detected.
"""

import subprocess

from instructor import AsyncInstructor
from langfuse.decorators import observe
from loguru import logger
from pydantic import BaseModel, Field

from commons.llm import call_llm
from commons.types import CodeAnswer
from commons.utils.logging import log_to_langfuse


class LintResult(BaseModel):
    return_code: int = Field(
        description="status code returned from ESLint"
    )  # 1 if errors, 0 if no errors
    output: str = Field(description="stdout messages from ESLint")
    error: str = Field(description="stderr messages from ESLint")
    input: str = Field(description="input code passed to ESLint")


def setup_linting():
    """Set up the linting environment by ensuring ESLint is installed."""
    try:
        # Check if npm is available
        subprocess.run(["npm", "--version"], capture_output=True, check=True)

        # Install ESLint locally if not present
        subprocess.run(["npm", "install", "eslint"], capture_output=True, check=True)
        return True
    except subprocess.SubprocessError as e:
        print(f"Failed to set up linting environment: {e}")
        return False


def lint_code(code: str, id: str) -> LintResult:
    """
    calls ESLint on the input code and returns the result as a LintResult object.
    """
    try:
        # Check if eslint is installed
        npm_check = subprocess.run(
            ["npm", "list", "eslint"],
            capture_output=True,
            text=True,
            check=False,
        )
        if npm_check.returncode != 0:
            setup_linting()
        result = subprocess.run(
            [
                "npx",
                "eslint",
                "--quiet",  # only report errors, ignore warnings
                "--stdin",  # read from stdin instead of default behaviour of files
            ],
            input=code,
            capture_output=True,
            text=True,
            check=False,
        )

        return LintResult(
            return_code=result.returncode,
            output=result.stdout,
            error=result.stderr,
            input=code,
        )
    except Exception as e:
        logger.error(f"Error linting answer {id}: {e}")
        return LintResult(
            return_code=0,
            output="",
            error=str(e),
            input=code,
        )


@observe(as_type="generation", capture_input=True, capture_output=True)
async def _fix_syntax_errors(
    client: AsyncInstructor,
    model: str,
    answer: CodeAnswer,
    linter_feedback: str,
    id: str,
) -> CodeAnswer:
    """
    takes in a code answer and attempts to fix any syntax errors.
    """
    syntax_error_prompt = f"""
    <system>
        Here is some code that you must fix:
        <base_code>
            {answer}
        </base_code>
        Here is the error found in <base_code>:
        <error_message>
            {linter_feedback}
        </error_message>
        <role>
            You are an expert coding agent. You must modify <base_code> to fix the errors found in <error_message>.
        </role>
    </system>
    """
    messages = [
        {
            "role": "system",
            "content": syntax_error_prompt,
        },
    ]

    kwargs = {
        "response_model": CodeAnswer,
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 64000,
        "top_p": 0.1,
    }

    logger.info(f"{id}: fixing errors identified by linter")
    try:
        result, completion = await call_llm(client, kwargs)
        log_to_langfuse(kwargs, result, completion)
        return result
    except Exception as e:
        # return original answer if failed to fix syntax errors
        logger.error(f"{id}: failed to fix errors: {e}")
        return answer


async def lint_and_fix_code(
    client: AsyncInstructor, model: str, answer: CodeAnswer, id: str, attempt: int = 1
) -> CodeAnswer:
    """
    @dev Executes ESlint on the input index.js file and will query LLM to fix any errors.
    @dev Will update the input answer object in-place with a fixed index.js file.
    @dev will recursively call itself 3 times to fix any syntax errors. Throw error on 3rd attempt.
    @param client: LLM Client object
    @param model: name of the LLM model used as a string
    @param answer: CodeAnswer object that is modified in-place
    @param qa_id: unique id for the code answer that is being modified.
    """
    # get the index which contains index.js
    js_index, _ = next(
        (i, file) for i, file in enumerate(answer.files) if file.filename == "index.js"
    )

    # lint index.js, if there are errors (return_code is 1), then fix them with _fix_syntax_errors()
    lint_response = lint_code(answer.files[js_index].content, id)
    if lint_response.return_code == 1:
        if attempt == 3:
            raise Exception(
                f"{id} failed to resolve linter errors after 3 attempts: {lint_response.output}"
            )
        # logger.info(f"{id} linter err: {lint_response.output}")
        # logger.info(f"{id} linter input: {lint_response.input}")
        fixed_answer = await _fix_syntax_errors(
            client, model, answer, lint_response.output, id
        )

        # lint the fixed answer
        return await lint_and_fix_code(
            client, model, fixed_answer, id, attempt=attempt + 1
        )

    # if linting was successful return corrected answer.
    elif lint_response.return_code == 0:
        return answer
    else:
        raise Exception(
            f"{id} unexpected linter return code: {lint_response.return_code} {lint_response.output}"
        )


def main():
    """
    main function used to for isolated testing of linter.py
    """
    print(setup_linting())

    bad_code = """
    const fuck = ["citizen", "resident", 'smile's', "undocumented"]
    """
    lint_code(bad_code, "test")


if __name__ == "__main__":
    main()
