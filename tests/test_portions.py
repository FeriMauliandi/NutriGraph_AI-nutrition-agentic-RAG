from src.tools.portions import normalize_unit, resolve_portion


def test_normalize_satuan_alias():
    assert normalize_unit("slice") == "lembar"
    assert normalize_unit("grams") == "gram"
    assert normalize_unit("sdm") == "sdm"
    assert normalize_unit("") == "porsi"


def test_porsi_nasi_dan_roti():
    grams, unit, note = resolve_portion("nasi goreng", 2, "porsi", "nasi goreng")
    assert (grams, unit) == (300.0, "porsi")
    assert "150 g/porsi" in note

    grams, unit, note = resolve_portion("roti bakar", 2, "slice", "roti bakar")
    assert (grams, unit) == (60.0, "lembar")
    assert "30 g/lembar" in note


def test_butir_telur_dan_berat_eksplisit():
    grams, _, note = resolve_portion("telur", 1, "butir", "telur")
    assert grams == 50.0
    assert "50 g/butir" in note

    grams, unit, note = resolve_portion("nasi", 150, "gram", "nasi")
    assert (grams, unit) == (150.0, "gram")
    assert note == "150 gram ≈ 150 g"


def test_sdm_minyak_dan_gelas_susu():
    grams, _, _ = resolve_portion("minyak goreng", 1, "sdm", "minyak")
    assert grams == 15.0

    grams, _, _ = resolve_portion("susu", 1, "gelas", "susu")
    assert grams == 240.0


def test_satuan_tidak_dikenal_memakai_default():
    grams, unit, _ = resolve_portion("makanan misterius", 1, "", "makanan misterius")
    assert (grams, unit) == (100.0, "porsi")
