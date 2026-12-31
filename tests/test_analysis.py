import pytest
from scripts.analyze_results import compare_images, summarize


def make_row(image_id, psnr, ssim, lpips):
    return {"image_id": image_id, "psnr": psnr, "ssim": ssim, "lpips": lpips}


BICUBIC = [make_row("0801", "26.0", "0.70", "0.40"),
           make_row("0802", "30.0", "0.80", "0.30")]
EDSR = [make_row("0801", "27.0", "0.75", "0.30"),
        make_row("0802", "33.0", "0.85", "0.35")]


def test_gains_are_sorted():
    rows = compare_images(BICUBIC, EDSR)
    assert [row["image_id"] for row in rows] == ["0802", "0801"]
    assert rows[0]["psnr_gain"] == pytest.approx(3.0)


def test_lower_lpips_is_a_gain():
    rows = compare_images(BICUBIC, EDSR)
    assert rows[0]["lpips_gain"] == pytest.approx(-0.05)
    assert rows[1]["lpips_gain"] == pytest.approx(0.10)


def test_summary():
    summary = {item["metric"]: item for item in summarize(compare_images(BICUBIC, EDSR))}
    assert summary["psnr"]["mean_gain"] == pytest.approx(2.0)
    assert summary["psnr"]["images_won"] == 2
    assert summary["lpips"]["images_won"] == 1


def test_missing_lpips():
    bicubic = [make_row("0801", "26.0", "0.70", "")]
    edsr = [make_row("0801", "27.0", "0.75", "")]
    rows = compare_images(bicubic, edsr)
    assert rows[0]["lpips_gain"] == ""
    assert rows[0]["bicubic_lpips"] == ""
    assert rows[0]["edsr_lpips"] == ""


def test_different_images():
    with pytest.raises(ValueError):
        compare_images(BICUBIC, EDSR[:1])


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="duplicate image_id"):
        compare_images(BICUBIC + [BICUBIC[0]], EDSR)


def test_missing_metric_column_rejected():
    bad = [{"image_id": "0801", "psnr": "26", "ssim": "0.7"}]
    with pytest.raises(ValueError, match="missing metric columns"):
        compare_images(bad, [EDSR[0]])


def test_non_finite_metric_rejected():
    bad = [make_row("0801", "nan", "0.7", "0.4")]
    with pytest.raises(ValueError, match="Non-finite"):
        compare_images(bad, [EDSR[0]])
