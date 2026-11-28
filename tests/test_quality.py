from quality import problems


def test_normal_day_has_no_problems():
    assert problems(85.0, 60.0, 0.25) == []


def test_missing_values_are_not_problems():
    assert problems(None, None, None) == []
    assert problems(70.0, None, None) == []


def test_high_below_low():
    assert problems(50.0, 60.0, 0.0) == ["high below low"]


def test_temperatures_out_of_range():
    assert problems(130.0, 60.0, 0.0) == ["high out of range"]
    assert problems(80.0, -40.0, 0.0) == ["low out of range"]


def test_rain_out_of_range():
    assert problems(80.0, 60.0, -0.1) == ["rain out of range"]
    assert problems(80.0, 60.0, 20.0) == ["rain out of range"]
