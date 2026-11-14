"""Import check for the hive_car_stack package skeleton."""


def test_hive_car_stack_imports():
    import hive_car_stack

    # A namespace package (wrong directory on sys.path) has no __file__ and no docstring.
    assert hive_car_stack.__file__ is not None
    assert hive_car_stack.__doc__
