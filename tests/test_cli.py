from battery_dispatch.cli import main


def test_main_says_hello(capsys):
    assert main() == 0
    assert "hello" in capsys.readouterr().out
