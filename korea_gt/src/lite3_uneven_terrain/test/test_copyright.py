import pytest


main = pytest.importorskip('ament_copyright.main').main


# Remove the skip once a copyright header is added to every source file.
@pytest.mark.skip(reason='No copyright header has been placed in the source files.')
@pytest.mark.copyright
@pytest.mark.linter
def test_copyright():
    rc = main(argv=['.', 'test'])
    assert rc == 0, 'Found errors'
