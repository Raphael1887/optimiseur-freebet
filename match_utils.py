def meme_evenement(match_a, match_b):
    if match_a["sport"] != match_b["sport"]:
        return False

    id_a = match_a.get("event_id")
    id_b = match_b.get("event_id")
    if id_a or id_b:
        return bool(id_a and id_b and id_a == id_b)

    return (
        match_a["home"].strip().casefold() == match_b["home"].strip().casefold()
        and match_a["away"].strip().casefold() == match_b["away"].strip().casefold()
        and match_a["commence_time"] == match_b["commence_time"]
    )
