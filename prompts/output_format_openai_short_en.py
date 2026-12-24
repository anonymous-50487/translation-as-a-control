output = {
    "type": "json_schema",
    "json_schema": {
        "name": "MoralizationOutput",
        "schema": {
            "type": "object",
            "properties": {
                    "contains_moralization": {"type": "boolean"},
                    },
                    "required": ["contains_moralization"],
                    "additionalProperties": False,
                },
        "strict": True,
    }}