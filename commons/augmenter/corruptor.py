import random
import re

good_tags = ["</script>"]


# --- 1. Define Corruption Strategies ---
def remove_random_closing_tag(html_string: str) -> str:
    """Finds all closing tags and removes one at random."""
    closing_tags = list(re.finditer(r"</\w+>", html_string))
    if not closing_tags:
        return html_string  # No closing tags to remove

    tag_to_remove = ""
    while True:
        tag_to_remove = random.choice(closing_tags)
        if tag_to_remove.group(0) in good_tags:
            break

    # print("tag_to_remove: ", tag_to_remove.group(0))

    start, end = tag_to_remove.span()

    # print(f"  - Strategy: Removing closing tag '{tag_to_remove.group(0)}'")
    return html_string[:start] + html_string[end:]


def mismatch_random_tag(html_string: str) -> str:
    """Finds a random closing tag and replaces it with a mismatched one."""
    closing_tags = list(re.finditer(r"</(\w+)>", html_string))
    if not closing_tags:
        return html_string

    tag_to_mismatch = ""
    while True:
        tag_to_mismatch = random.choice(closing_tags)
        if tag_to_mismatch.group(0) in good_tags:
            break

    tag_name = tag_to_mismatch.group(1)

    # Simple logic to create a mismatch
    new_tag_name = "span" if tag_name == "div" else "div"
    mismatched_tag = f"</{new_tag_name}>"

    start, end = tag_to_mismatch.span()

    # print(
    #     f"  - Strategy: Mismatching '{tag_to_mismatch.group(0)}' with '{mismatched_tag}'"
    # )
    return html_string[:start] + mismatched_tag + html_string[end:]


def remove_quotes_from_attribute(html_string: str) -> str:
    """Finds a random attribute with quotes and removes them."""
    # This regex finds patterns like `class="some-class"` or `id='main'`
    attributes_with_quotes = list(
        re.finditer(r'(\w+)=["\']([^"\']*)["\']', html_string)
    )
    if not attributes_with_quotes:
        return html_string

    attr_to_change = random.choice(attributes_with_quotes)
    attr_name = attr_to_change.group(1)
    attr_value = attr_to_change.group(2)

    # Rebuild the attribute without quotes
    new_attribute = f"{attr_name}={attr_value}"

    start, end = attr_to_change.span()

    # print(f"  - Strategy: Removing quotes from '{attr_to_change.group(0)}'")
    return html_string[:start] + new_attribute + html_string[end:]


def add_stray_tag(html_string: str) -> str:
    """Adds a stray opening or closing tag in a random location."""
    tags = ["<div>", "</span>", "<p>", "</a>"]
    stray_tag = random.choice(tags)

    # Insert the stray tag at a random position within the body
    body_match = re.search(r"<body.*?>", html_string, re.DOTALL)
    if not body_match:
        # Fallback: insert anywhere if no body tag is found
        insert_pos = random.randint(0, len(html_string))
    else:
        # Insert somewhere after the opening <body> tag
        insert_pos = random.randint(body_match.end(), len(html_string) - 1)

    # print(f"  - Strategy: Adding stray tag '{stray_tag}'")
    return html_string[:insert_pos] + stray_tag + html_string[insert_pos:]


# --- 2. Main Function to Introduce an Error ---
def introduce_syntax_error(html_string: str) -> str:
    """
    Takes an HTML string and applies one of the corruption strategies.

    Args:
        html_string: The valid HTML content as a string.

    Returns:
        A new string with a syntax error introduced.
    """
    # List of available corruption functions
    corruption_strategies = [
        remove_random_closing_tag,
        mismatch_random_tag,
        # remove_quotes_from_attribute,
        # add_stray_tag,
    ]

    # Choose a random strategy to apply
    chosen_strategy = random.choice(corruption_strategies)

    # print(f"Attempting to corrupt HTML using '{chosen_strategy.__name__}'...")
    corrupted_html = chosen_strategy(html_string)

    return corrupted_html

    # # --- 3. Example Usage ---
    # if __name__ == "__main__":
    #     # This is an example of an input HTML string
    #     # In a real application, you might read this from a file
    #     # Use boat.html as the example input HTML string
    #     sample_html = ""
    #     with open("boat.html", encoding="utf-8") as f:
    #         sample_html = f.read()

    #     # Get the corrupted version of the HTML
    #     broken_html = introduce_syntax_error(sample_html)

    #     with open("boat2.html", "w", encoding="utf-8") as f:
    #         f.write(broken_html)
    print("Corrupted HTML saved to boat2.html")
