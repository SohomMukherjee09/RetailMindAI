def build_filters(
    role,
    source_types=None,
    department=None,
    effective_date=None,
    version=None,
):
    permissions = {
        "claims_officer": ["shared", "claims_officer"],
        "claims_reviewer": [
            "shared",
            "claims_officer",
            "claims_reviewer",
        ],
    }

    if role not in permissions:
        raise PermissionError("Missing or unknown role")

    filters = [
        {"access_level": {"$in": permissions[role]}}
    ]

    if source_types is not None:
        if not source_types:
            raise ValueError("source_types cannot be empty")

        filters.append({
            "source_type": {"$in": source_types}
        })

    if department:
        filters.append({"department": department})

    if effective_date:
        filters.append({"effective_date": effective_date})

    if version:
        filters.append({"version": version})

    if len(filters) == 1:
        return filters[0]

    return {"$and": filters}