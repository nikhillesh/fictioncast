import os
from pathlib import Path
from fictioncast.config import load_config
from fictioncast.utils.file_io import read_json
from fictioncast.providers.image import ImageProvider
from fictioncast.stages.images import _launch_gradio_ui

project_dir = Path("D:/Fiction Cast/projects/sample_story")
images_dir = project_dir / "stage_6_images"
approved_dir = project_dir / "approved"

scenes_path = project_dir / "stage_3_scenes" / "scenes.json"
prompts_path = project_dir / "stage_5_prompts" / "prompts.json"

scenes_data = read_json(scenes_path).get("scenes", [])
prompts_data = read_json(prompts_path).get("prompts", [])
style_profile = read_json(prompts_path).get("style_profile", "")

class MockImageProvider(ImageProvider):
    def generate_image(self, prompt, output_path, style_profile=""):
        with open(output_path, "w") as f:
            f.write("mock image content")

image_provider = MockImageProvider()

# Let's directly import the functions we need to test
# Since they are nested inside _launch_gradio_ui, we can't easily import them.
# I will copy the exact logic of approve_image and save_ambients here to test it

def test_approve_image(index, selected_path):
    import shutil
    scene_id = scenes_data[index]["scene_id"]
    
    if selected_path and Path(selected_path).exists():
        selected_p = Path(selected_path).resolve()
        
        # Delete old approved image if it exists
        for ext in [".png", ".jpg"]:
            old_appr = approved_dir / f"{scene_id}{ext}"
            if old_appr.exists() and old_appr.resolve() != selected_p:
                try:
                    old_appr.unlink()
                except Exception as e:
                    print(f"Could not delete old approved image {old_appr}: {e}")
                
        dst_path = approved_dir / f"{scene_id}{selected_p.suffix}"
        if dst_path.resolve() != selected_p:
            shutil.copy2(selected_path, dst_path)
            
    print(f"Approved image for scene {scene_id} -> {dst_path}")
    return dst_path

def test_save_ambients(dropdown_vals):
    for i, scene in enumerate(scenes_data):
        scene["ambient_tracks"] = dropdown_vals[i]
    
    from fictioncast.utils.file_io import write_json
    full_scenes = read_json(scenes_path)
    full_scenes["scenes"] = scenes_data
    write_json(scenes_path, full_scenes)
    print("Saved ambients successfully!")

print("--- Testing Image Approve ---")
# Create a dummy generated image
test_gen_img = images_dir / "001_12345.png"
with open(test_gen_img, "w") as f:
    f.write("new generated image content")

approved_img = test_approve_image(0, str(test_gen_img))
assert approved_img.exists()
assert approved_img.read_text() == "new generated image content"

# Approve it again (simulating clicking approve twice)
print("Approving again...")
test_approve_image(0, str(approved_img))
assert approved_img.read_text() == "new generated image content"

print("--- Testing Ambient Saves ---")
test_save_ambients([["wind.mp3", "rain.wav"], ["city.mp3"]])
# Read back and verify
re_read = read_json(scenes_path)["scenes"]
assert re_read[0]["ambient_tracks"] == ["wind.mp3", "rain.wav"]
assert re_read[1]["ambient_tracks"] == ["city.mp3"]

test_save_ambients([["fire.mp3"], []])
re_read = read_json(scenes_path)["scenes"]
assert re_read[0]["ambient_tracks"] == ["fire.mp3"]
assert re_read[1]["ambient_tracks"] == []

print("ALL TESTS PASSED!")
