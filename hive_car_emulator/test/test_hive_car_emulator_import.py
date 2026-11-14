"""Import check for the hive_car_emulator package skeleton."""


def test_hive_car_emulator_imports():
    import hive_car_emulator

    # A namespace package (wrong directory on sys.path) has no __file__ and no docstring.
    assert hive_car_emulator.__file__ is not None
    assert hive_car_emulator.__doc__
