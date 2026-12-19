"""Model preset for mistral-5-nano in Open WebUI. Runs inside the mistral-webui container
(./webui.sh configure, or automatically on ./webui.sh start).

- Web Search on by default in every new chat (exposes search_web + fetch_url tools).
- Native function calling: the model decides when to search / open a URL.
- Only the useful builtin tool categories, so each request carries far fewer tool tokens.

  --if-missing  only create the preset if it does not exist yet (keeps your edits)
  --force       create or overwrite it
"""
import asyncio
import sys

from open_webui.models.models import ModelForm, Models
from open_webui.models.users import Users

MODEL_ID = "mistral-5-nano"
KEEP = {"web_search", "knowledge", "files", "time", "user_input", "memory"}
ALL = ["artifacts", "automations", "calendar", "canvas", "channels", "chats", "code_interpreter",
       "files", "image_generation", "knowledge", "memory", "models", "notes", "notifications",
       "skills", "subagents", "tasks", "time", "todos", "tools", "user_input", "users",
       "video_generation", "visualizations", "web_search"]


async def main():
    exists = await Models.get_model_by_id(MODEL_ID)
    if exists and "--force" not in sys.argv:
        return
    admin = await Users.get_first_user()
    if admin is None:
        print("model preset: open the UI and create your account (the first one is the admin), "
              "then run ./webui.sh configure")
        return
    form = ModelForm(
        id=MODEL_ID,
        base_model_id=None,
        name="Mistral 5 Nano",
        params={"function_calling": "native"},
        meta={
            "description": "Mistral 5 Nano (NemoChonk-Nano-95B-A7B, MoE) running locally on llama.cpp",
            "capabilities": {"web_search": True, "file_upload": True, "citations": True,
                             "vision": False, "image_generation": False, "code_interpreter": False,
                             "builtin_tools": True},
            "defaultFeatureIds": ["web_search"],
            "builtinTools": {c: c in KEEP for c in ALL},
        },
    )
    if exists:
        r = await Models.update_model_by_id(MODEL_ID, form)
    else:
        r = await Models.insert_new_model(form, admin.id)
    print("model preset saved" if r else "model preset: save FAILED")


asyncio.run(main())
