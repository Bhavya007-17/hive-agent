"""Import check for the hive_agent package skeleton."""


def test_hive_agent_imports():
    import hive_agent

    # A namespace package (wrong directory on sys.path) has no __file__ and no docstring.
    assert hive_agent.__file__ is not None
    assert hive_agent.__doc__
