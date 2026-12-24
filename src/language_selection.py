SUPPORTED_LANGUAGES = ("de", "en", "fr")
ALL_LANGUAGES = frozenset(SUPPORTED_LANGUAGES)


def selected_languages(input_language):
    if input_language is None:
        return ALL_LANGUAGES

    value = input_language.strip().lower()
    if value == "multi":
        return ALL_LANGUAGES

    languages = frozenset(value.split("+"))
    if not languages or not languages.issubset(ALL_LANGUAGES):
        raise ValueError(
            "input_language must contain only de, en, and fr, joined with '+', "
            "or be 'multi'."
        )
    return languages


def is_all_languages(input_language):
    return selected_languages(input_language) == ALL_LANGUAGES


def language_group_name(input_language):
    languages = selected_languages(input_language)
    return "+".join(language for language in SUPPORTED_LANGUAGES if language in languages)