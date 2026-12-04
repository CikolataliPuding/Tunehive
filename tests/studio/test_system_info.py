"""The System info window and the server button in the top bar."""

from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from tunehive.core.errors import TunehiveError
from tunehive.core.models.hardware import HardwareInfo
from tunehive.core.ssh.facts import ServerFacts, parse_facts
from tunehive.protocol.hub_api import TeamMember
from tunehive.protocol.jobs import WorkerHardware, WorkerInfo
from tunehive.studio.chrome import TopBar
from tunehive.studio.i18n import install_language
from tunehive.studio.system_info import HUB, THIS_COMPUTER, SystemInfoDialog


@pytest.fixture(autouse=True)
def english(qapp: QApplication) -> Iterator[None]:
    install_language(qapp, "en")
    yield


def laptop(host: str) -> ServerFacts:
    return parse_facts(
        host,
        "os=Ubuntu 26.04.1 LTS\ncpus=4\nmemory_kb=6971252\npython=3.14.4\ntunehive=<b>v0.1.0</b>\n",
    )


def unreachable(host: str) -> ServerFacts:
    raise TunehiveError("ssh.unreachable", host=host)


def test_tabs_for_this_computer_each_server_and_the_hub(qtbot: QtBot) -> None:
    dialog = SystemInfoDialog(["lab-laptop", "gpu-box"], load=False, read=laptop)
    qtbot.addWidget(dialog)
    titles = [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())]
    assert titles == ["This computer", "SSH · lab-laptop", "SSH · gpu-box", "Hub"]
    dialog.show_tab("gpu-box")
    assert dialog.current_tab() == "gpu-box"
    dialog.show_tab(HUB)
    assert dialog.current_tab() == HUB
    dialog.show_tab(THIS_COMPUTER)
    assert dialog.current_tab() == THIS_COMPUTER


def test_a_server_tab_shows_what_the_server_is(qtbot: QtBot) -> None:
    dialog = SystemInfoDialog(["lab-laptop"], load=False, read=laptop)
    qtbot.addWidget(dialog)
    tab = dialog.servers["lab-laptop"]
    tab.load()
    qtbot.waitUntil(lambda: tab.facts is not None, timeout=5000)
    shown = tab.grid.values()
    assert shown["System"] == "Ubuntu 26.04.1 LTS"
    assert shown["Processor"] == "4 cores"
    assert "CPU (slow)" in shown["GPU"]
    assert shown["uv"] == "not installed"
    assert shown["Tunehive"] == "<b>v0.1.0</b>"  # a server's text is never rich text
    assert "Connected" in tab.status.text()


def test_an_unreachable_server_says_why(qtbot: QtBot) -> None:
    dialog = SystemInfoDialog(["lab-laptop"], load=False, read=unreachable)
    qtbot.addWidget(dialog)
    tab = dialog.servers["lab-laptop"]
    tab.load()
    qtbot.waitUntil(tab.reload.isEnabled, timeout=5000)
    assert tab.facts is None
    assert "lab-laptop" in tab.status.text()


def test_the_hub_tab(qtbot: QtBot) -> None:
    dialog = SystemInfoDialog([], load=False)
    qtbot.addWidget(dialog)
    dialog.hub.show_hub(None, "off", "", None, None, [])
    assert "Not connected" in dialog.hub.status.text()
    member = TeamMember(
        user_id="u_ayse", display_name="Ayşe", online=True, last_seen=None, current_run=None
    )
    dialog.hub.show_hub("http://hub.lan:8000", "connected", "", "u_me", "admin", [member])
    assert dialog.hub.grid.values()["Address"] == "http://hub.lan:8000"
    assert dialog.hub.members.values() == {"Ayşe": "online"}
    worker = WorkerInfo(
        worker_id="w1",
        name="gpu-1",
        online=True,
        last_seen=datetime.now(UTC),
        hardware=WorkerHardware(device="cuda", device_name="RTX A6000"),
        running_job_id=None,
        queued_jobs=2,
    )
    dialog.hub.show_workers([worker])
    assert dialog.hub.workers.values() == {"gpu-1": "online · RTX A6000 · 2 waiting"}


def test_the_top_bar_shows_system_info_and_a_connected_server(qtbot: QtBot) -> None:
    bar = TopBar()
    qtbot.addWidget(bar)
    bar.set_hardware(
        HardwareInfo(device="cuda", device_name="RTX 3050", total_memory_bytes=4 << 30)
    )
    assert bar.hardware.text() == "System info"
    assert "RTX 3050" in bar.hardware.toolTip()
    bar.set_servers([], "none")
    assert bar.server.text() == "Connect a server"
    bar.set_servers(["lab-laptop"], "connected")
    assert bar.server.text() == "● Connected to lab-laptop"
    assert bar.server.property("state") == "connected"
    bar.set_servers(["lab-laptop", "gpu"], "connected")
    assert bar.server.text() == "● Connected to 2 servers"
    bar.set_servers(["lab-laptop"], "error")
    assert bar.server.property("state") == "error"


def bare_laptop(host: str) -> ServerFacts:
    return parse_facts(host, "os=Ubuntu 26.04.1 LTS\ncpus=4\npython=3.14.4\n")


def test_a_server_without_uv_and_tunehive_offers_one_button(qtbot: QtBot) -> None:
    dialog = SystemInfoDialog(["lab-laptop"], load=False, read=bare_laptop)
    qtbot.addWidget(dialog)
    tab = dialog.servers["lab-laptop"]
    tab.load()
    qtbot.waitUntil(lambda: tab.facts is not None, timeout=5000)
    assert tab.install.text() == "Install uv and Tunehive"
    assert "astral.sh" in tab.install_note.text()
    with qtbot.waitSignal(tab.install_requested) as requested:
        tab.install.click()
    assert requested.args == ["lab-laptop", True]
    tab.set_installing(True)
    assert "Installing uv, then Tunehive" in tab.status.text()
    assert tab.install.isHidden()


def test_a_server_with_uv_offers_tunehive_only(qtbot: QtBot) -> None:
    def with_uv(host: str) -> ServerFacts:
        return parse_facts(host, "os=Ubuntu\nuv=0.9.0\n")

    dialog = SystemInfoDialog(["gpu-box"], load=False, read=with_uv)
    qtbot.addWidget(dialog)
    tab = dialog.servers["gpu-box"]
    tab.load()
    qtbot.waitUntil(lambda: tab.facts is not None, timeout=5000)
    assert tab.install.text() == "Install Tunehive"
    with qtbot.waitSignal(tab.install_requested) as requested:
        tab.install.click()
    assert requested.args == ["gpu-box", False]


def test_a_server_with_tunehive_needs_no_button(qtbot: QtBot) -> None:
    dialog = SystemInfoDialog(["lab-laptop"], load=False, read=laptop)
    qtbot.addWidget(dialog)
    tab = dialog.servers["lab-laptop"]
    tab.load()
    qtbot.waitUntil(lambda: tab.facts is not None, timeout=5000)
    assert tab.install.isHidden()
