"""
The frozen cache re-runs its layers once per sample.

On ZAYA that is 124 samples over layers 0..28, and the experts those layers
need are 4-bit in the payload. Streaming them means 11.7 GB of
dequantization per sample; the resident set means it once. The build spent
about 32 s per sample on a real T4 against a 4.93 ms matmul layer, so the
dequant is the whole cost and the matmul is noise.

Two things have to hold and neither is visible from the outside: the
resident set is actually built for the frozen layers, and it is actually
released afterwards. Holding both it and the trainable layers resident is
how make_resident's budget check skips the second one, which is a slowdown
that looks like a hardware limit.
"""
from pathlib import Path

def _source(name: str) -> str:
    path = Path(__file__).resolve().parent.parent / "usaf" / "trainer" / name
    return path.read_text(encoding="utf-8")


def test_the_cache_layers_are_built_resident():
    src = _source("frozen.py")
    assert "cache.make_resident(_cache_layers)" in src, (
        "the frozen layers are still streamed once per sample"
    )


def test_the_resident_set_outlives_the_importance_pass():
    # The frozen cache's resident set must still be alive when the importance
    # pass runs, and gone after it.
    #
    # It used to be cleared right after the build, which is before. The
    # importance pass replays every layer by calling the module directly, and
    # that call relies on the pre-hook having populated the expert weights from
    # the resident set. With it gone the module has no gate_up_proj and the run
    # dies with AttributeError - after an hour of cache building, on ZAYA, with
    # a log full of healthy progress lines and no hint of what went wrong.
    frozen = _source("frozen.py")
    assert "cache.make_resident(_cache_layers)" in frozen, (
        "the cache layers are never made resident, so the build streams instead"
    )
    i_make = frozen.find("cache.make_resident(_cache_layers)")
    i_free = frozen.find("cache.free_frozen(detach_at)")
    assert 0 <= i_make < i_free, (
        "it is freed before it is built, which does nothing at all"
    )
    assert "cache._resident.clear()" not in frozen
    selection = _source("selection.py")
    i_clear = selection.find("cache._resident.clear()")
    i_imp = selection.find("imp_store = TopKImportanceStore")
    assert 0 <= i_imp < i_clear, (
        "the resident set is cleared before the importance pass reads it; "
        "the module loses its expert weights and raises AttributeError"
    )
    # ...and the build runs before the selection that releases it.
    loop = _source("loop.py")
    assert 0 <= loop.find("= build_activation_cache(") < loop.find("= initial_selection(")

def test_the_resident_set_is_released_only_after_the_importance_pass():
    # ...and it is still released. Keeping 11.7 GB for the whole run is how the
    # trainable layers' own resident set gets skipped for want of memory.
    src = _source("selection.py")
    assert src.count("cache._resident.clear()") == 1, (
        "cleared zero times it is leaked; more than once is a second release "
        "point that the importance pass has already run through"
    )
    i_imp = src.find("imp_store = TopKImportanceStore")
    i_clear = src.find("cache._resident.clear()")
    assert i_clear > i_imp > 0, (i_clear, i_imp)
    i_active = src.find("cache._resident_active = False")
    assert 0 <= i_active <= i_clear + 200, (
        "the flag is left True while the set is empty, so the next caller "
        "believes a resident set exists and skips rebuilding it"
    )


def test_the_trainable_resident_call_is_still_there():
    src = _source("loop.py")
    assert "cache.make_resident(train_layers)" in src, (
        "the trainable layers lost their resident set"
    )


def test_only_frozen_layers_are_made_resident_for_the_cache():
    src = _source("frozen.py")
    i_filter = src.find("if i <= detach_at")
    assert i_filter != -1, (
        "nothing bounds the cache resident set to the frozen layers, so it "
        "would cover all 40 and skip the trainable one"
    )
