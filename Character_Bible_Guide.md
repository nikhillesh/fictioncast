# FictionCast Character Bible Documentation

The **Character Bible** in FictionCast is a feature designed to maintain visual consistency across all generated images by ensuring that character descriptions remain constant throughout the pipeline stages.

---

## 1. Where is the Character Bible Defined?

The character bible is defined in YAML configuration files under the `characters:` mapping block. You can define it in three layers:

### Layer A: Global Configuration (`config.yaml`)
You can define a default list of characters directly in the global `config.yaml` file in the root directory:
```yaml
characters:
  walter:
    description: "young male student, thin face, messy brown hair, wearing a 1920s style vest and trousers, holding a lantern, looking anxious"
  keziah:
    description: "bent old crone, shrivelled chin, long nose, wearing shapeless brown robes, looking malevolent"
  brown_jenkin:
    description: "small furry hybrid rat-like creature, tiny evilly-human bearded face, small human-like paws"
```

### Layer B: Custom Config Override
You can define the character bible in a custom YAML config file (e.g., `witch_house_characters.yaml`) and specify it at runtime via the `--config` flag:
```powershell
.\.venv\Scripts\python.exe -m fictioncast run "D:\Fiction Cast\books\the-dreams-in-the-witch-house.pdf" --config "D:\Fiction Cast\witch_house_characters.yaml"
```

### Layer C: Per-Book Override
Alternatively, you can place a `config.yaml` file inside the book's project directory:
`projects/<book-slug>/config.yaml`

---

## 2. Technical Implementation & Pipeline Flow

The character bible is loaded at startup and injected during **Stage 5 (AI Image Prompt Generation)**.

### Pipeline Execution Flow

```mermaid
graph TD
    A[Load CLI/YAML Config] --> B(Extract config.characters Dictionary)
    B --> C[Stage 5: run_prompts]
    C --> D{Is character present in scene?}
    D -- Yes --> E[Lookup character description in Bible]
    E --> F[Inject into GPT-4o Prompt under 'Character Visual Guidelines']
    D -- No --> G[Skip Character Bible Injection]
    F --> H[GPT-4o compiles detailed image prompt]
    G --> H
    H --> I[Stage 6: ImageProvider sends prompt to DALL-E 3 / SDXL]
```

### Step-by-Step Execution Details:

1. **Configuration Resolution**:
   When the pipeline is initialized, the configuration loader in `fictioncast/config.py` merges all configuration layers (defaults, global config, custom configs, and CLI overrides) and stores the character bible under the `Config.characters` attribute.

2. **Stage 5 Initialization**:
   During Stage 5 (`run_prompts`), the pipeline orchestrator (`fictioncast/pipeline.py`) calls:
   ```python
   run_prompts(
       project_dir, 
       llm=llm, 
       style_profile=self.config.image_style_profile,
       characters=self.config.characters
   )
   ```

3. **Dynamic Prompt Construction**:
   Inside Stage 5, the program iterates through all scenes. For each scene, it calls `llm.generate_image_prompt(scene, style_profile, characters)`.
   In `fictioncast/providers/llm.py`, the system prompt generator scans the characters present in the scene and checks if they exist in the character bible using a case-insensitive match:
   ```python
   if characters_bible and scene.get('characters'):
       user_prompt += "\nCharacter Visual Guidelines:\n"
       for char in scene.get('characters', []):
           for bible_name, bible_data in characters_bible.items():
               if bible_name.lower() in char.lower() or char.lower() in bible_name.lower():
                   desc = bible_data.get('description', '')
                   user_prompt += f"- {char}: {desc}\n"
   ```

4. **Sending to LLM**:
   GPT-4o receives the visual guidelines (e.g. `- Walter: young male student, thin face, messy brown hair, holding a lantern`) along with other scene parameters (title, location, mood, key visuals). It integrates these physical descriptions directly into the compiled prompt.

5. **Image Generation**:
   In Stage 6, DALL-E 3 or SDXL receives the prompt containing the visual descriptions verbatim. Since the character descriptions are baked into the prompt text, the generated images are visually consistent for all characters across different scenes.
