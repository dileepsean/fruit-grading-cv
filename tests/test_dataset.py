"""Archive path rules for the FruitNet zip."""

from fruitcv.dataset import burst_id, classify_archive_path


def test_class_folder_names_used_by_fruitnet():
    assert classify_archive_path("Processed Images_Fruits/Good Quality_Fruits/Apple_Good/a.jpg") == ("apple", "good")
    assert classify_archive_path("Processed Images_Fruits/Bad Quality_Fruits/Guava_Bad/b.jpg") == ("guava", "bad")
    assert classify_archive_path(r"Bad Quality_Fruits\Lime_Bad\c.jpeg") == ("lime", "bad")
    assert classify_archive_path("Orange/Good/d.png") == ("orange", "good")
    assert classify_archive_path("Pomegranate/Bad/e.jpg") == ("pomegranate", "bad")


def test_banana_mixed_and_non_images_are_left_out():
    assert classify_archive_path("Good Quality_Fruits/Banana_Good/a.jpg") is None
    assert classify_archive_path("Mixed Quality_Fruits/Apple_Mixed/a.jpg") is None
    assert classify_archive_path("Good Quality_Fruits/Apple_Good/readme.txt") is None
    assert classify_archive_path("Good Quality_Fruits/Apple_Good/") is None


def test_lemon_folder_maps_to_the_lime_stand_in():
    assert classify_archive_path("Lemon_Good/a.jpg") == ("lime", "good")


def test_burst_id_keeps_a_clock_minute_together():
    early = burst_id("Apple_Good/IMG20200728175856.jpg", "apple", "good")
    same_minute = burst_id("Apple_Good/IMG20200728175859.jpg", "apple", "good")
    next_minute = burst_id("Apple_Good/IMG20200728175907.jpg", "apple", "good")
    suffixed = burst_id("Pomegranate_Good/20190820_143522_22896.jpg", "pomegranate", "good")
    plain = burst_id("Pomegranate_Good/20190820_143522.jpg", "pomegranate", "good")
    assert early == same_minute
    assert early != next_minute
    assert suffixed == plain


def test_burst_id_buckets_camera_counters():
    a = burst_id("Guava_Good/IMG_8297.JPG", "guava", "good")
    b = burst_id("Guava_Good/IMG_8300.JPG", "guava", "good")
    c = burst_id("Guava_Good/IMG_8304.JPG", "guava", "good")
    assert a == b
    assert a != c
