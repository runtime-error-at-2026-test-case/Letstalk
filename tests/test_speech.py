"""Speech: Bangla text never reaches an English voice, sounds are cached, and one failure doesn't stop speech."""

from types import SimpleNamespace

import pytest

from letstalk.realtime.speech import Speaker, prefetch

ENGLISH = SimpleNamespace(id="zira", name="Microsoft Zira Desktop - English (United States)", languages=["en-US"])
DAVID = SimpleNamespace(id="david", name="Microsoft David Desktop - English (United States)", languages=["en-US"])
BENGALI = SimpleNamespace(id="bn1", name="Some Voice", languages=["bn-BD"])


class FakeEngine:
    def __init__(self, voices=(DAVID, ENGLISH)):
        self.voices, self.props, self.spoken = list(voices), {"voice": "david"}, []

    def getProperty(self, name):
        return self.voices if name == "voices" else self.props[name]

    def setProperty(self, name, value):
        self.props[name] = value

    def say(self, text):
        self.spoken.append((self.props["voice"], text))

    def runAndWait(self):
        pass


class Online:
    """Stands in for gTTS and the sound player."""

    def __init__(self):
        self.requests, self.played, self.fail = [], [], False

    def synth(self, text, path):
        self.requests.append(text)
        path.write_bytes(b"half")
        if self.fail:
            raise OSError("no internet")
        path.write_text(text, encoding="utf-8")

    def play(self, path):
        self.played.append(path.read_text(encoding="utf-8"))


def speak(engine, online, cache, *texts, **kw):
    s = Speaker(cache=cache, engine=lambda: engine, synth=online.synth, play=online.play, **kw)
    for t in texts:
        s.say(t)
    s.close()
    s.join(10)


def test_each_word_goes_to_a_voice_of_its_own_language(tmp_path):
    engine, online = FakeEngine(), Online()
    speak(engine, online, tmp_path, "hello", "চা", "water")
    assert engine.spoken == [("david", "hello"), ("david", "water")]
    assert online.played == ["চা"]


def test_installed_bengali_voice_is_preferred(tmp_path):
    engine, online = FakeEngine([DAVID, ENGLISH, BENGALI]), Online()
    speak(engine, online, tmp_path, "চা", "water", voice="zira")
    assert engine.spoken == [("bn1", "চা"), ("zira", "water")] and online.requests == []


def test_a_word_is_requested_only_once(tmp_path):
    online = Online()
    speak(FakeEngine(), online, tmp_path, "চা", "চা")
    speak(FakeEngine(), online, tmp_path, "চা")  # next start of the app
    assert online.requests == ["চা"] and online.played == ["চা"] * 3


def test_failure_is_reported_once_and_speech_goes_on(tmp_path, capsys):
    engine, online = FakeEngine(), Online()
    online.fail = True
    speak(engine, online, tmp_path, "চা", "মা", "hello")
    assert engine.spoken == [("david", "hello")] and online.played == []
    assert capsys.readouterr().out.count("no internet") == 1
    online.fail = False
    speak(engine, online, tmp_path, "চা")  # the half-written file was not kept
    assert online.played == ["চা"]


def test_bangla_works_without_any_windows_voice(tmp_path):
    def broken():
        raise RuntimeError("no speech engine")

    online = Online()
    s = Speaker(cache=tmp_path, engine=broken, synth=online.synth, play=online.play)
    s.say("hello"), s.say("চা"), s.close(), s.join(10)
    assert online.played == ["চা"]


def test_prefetch_gets_only_missing_bangla_words(tmp_path):
    online = Online()
    speak(FakeEngine(), online, tmp_path, "চা")
    assert prefetch(["চা", "মা", "TV"], cache=tmp_path, synth=online.synth) == 1
    assert online.requests == ["চা", "মা"]


def test_missing_gtts_says_how_to_install_it(tmp_path, monkeypatch):
    import sys

    from letstalk.realtime.speech import gtts_synth

    monkeypatch.setitem(sys.modules, "gtts", None)
    with pytest.raises(RuntimeError, match="pip install gTTS"):
        gtts_synth("চা", tmp_path / "x.mp3")
