import os, re
import discord
from typing import Literal
from discord.ext import commands
from extractor import extract_phrase, warmup

#intents
intents = discord.Intents.default()
intents.message_content = True #required to read message text
bot = commands.Bot(command_prefix=None, intents=intents)

#per-channel toggle store (in memory)
#True = enabled, False = disabled / missing = disabled
channel_switch: dict[int, bool] = {}

#helper functions
CJK_RANGE = r"\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"

EMOJI_CUSTOM_RE = re.compile(r"<a?:([A-Za-z0-9_~\-]+):\d+>")
EMOJI_SHORTCODE_RE = re.compile(r":([A-Za-z0-9_~\-]+):")

def extract_last_piece(text: str) -> str:
    token_pattern = rf"""
        <a?:[A-Za-z0-9_~\-]+:\d+>      |  # custom emoji <:name:ID> / <a:name:ID>
        :[A-Za-z0-9_~\-]+:             |  # shortcode :name:
        [{CJK_RANGE}]+                  |  # CJK runs
        [A-Za-z0-9]+(?:'[A-Za-z0-9]+)?     # ASCII word
    """
    tokens = re.findall(token_pattern, text, flags=re.VERBOSE)
    if not tokens:
        return ""
    last = tokens[-1]
    # If it's CJK, use last char
    if re.fullmatch(rf"[{CJK_RANGE}]+", last):
        return last[-1]
    return last

EMOJI_CUSTOM_RE = re.compile(r"<a?:([A-Za-z0-9_~\-]+):(\d+)>")
EMOJI_SHORTCODE_RE = re.compile(r":([A-Za-z0-9_~\-]+):")

def render_token_for_send(token: str, guild: discord.Guild | None) -> str:
    m = EMOJI_CUSTOM_RE.fullmatch(token)
    if m:
        return token  # already <:name:ID>, will render

    m = EMOJI_SHORTCODE_RE.fullmatch(token)
    if m and guild:
        name = m.group(1)
        for e in guild.emojis:
            if e.name == name:
                return str(e)  # returns <:name:ID> (or <a:name:ID>)
        return token  # fallback to :name:
    return token


def should_reply(channel_id: int) -> bool:
    #default OFF
    return channel_switch.get(channel_id, False)

#slash commands
@bot.tree.command(name="toggle", description="Turn auto-reply on/off for THIS channel.")
async def toggle(interaction: discord.Interaction, state: Literal["on", "off"]):
    on = (state == "on")
    channel_switch[interaction.channel_id] = on
    await interaction.response.send_message(
        f"Auto-reply is now **{'ON' if on else 'OFF'}** in <#{interaction.channel_id}>.",
        ephemeral=True
    )

@bot.tree.command(name="status", description="Show auto-reply status for THIS channel.")
async def status(interaction: discord.Interaction):
    on = should_reply(interaction.channel_id)
    await interaction.response.send_message(
        f"Auto-reply is currently **{'ON' if on else 'OFF'}** in <#{interaction.channel_id}>.",
        ephemeral=True
    )

#quick health check
@bot.tree.command(name="ping", description="Test if the bot is alive.")
async def ping(interaction: discord.Interaction):
    await interaction.response.send_message("Pong!", ephemeral=True)

#slash commands error catcher
@bot.tree.error
async def on_app_command_error(interaction: discord.Interaction, error: Exception):
    try:
        msg = f"Command error: `{type(error).__name__}: {error}`"
        if interaction.response.is_done():
            await interaction.followup.send(msg, ephemeral=True)
        else:
            await interaction.response.send_message(msg, ephemeral=True)
    except Exception:
        pass
    print("Slash command error:", repr(error))

#events
@bot.event
async def on_ready():
    try:
        await warmup()  # first generation is faster afterwards
    except Exception as e:
        print(e)
    synced = await bot.tree.sync()
    print(f"Synced {len(synced)} slash command(s).")
    print(f"Logged in as {bot.user} (ID: {bot.user.id})")

@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if not should_reply(message.channel.id):
        return
    # ignore commands
    if message.content.startswith("/") or message.content.startswith("!"):
        return

    # 1) ask local model for the phrase (non-blocking via to_thread)
    try:
        phrase = await extract_phrase(message.content)
    except Exception as e:
        print("LLM extract failed:", e)
        phrase = ""  # fallback below

    # 2) simple fallback if model produced nothing
    if not phrase:
        # last resort: last 2–3 visible chars (quick heuristic)
        clean = re.sub(r"\s+", "", message.content)
        phrase = clean[-3:] if len(clean) >= 3 else clean

    # avoid loops / empties
    if not phrase or phrase == "在哪":
        return

    # 3) render emoji shortcodes/custom emojis to renderable tags
    send_token = render_token_for_send(phrase, message.guild)

    try:
        await message.channel.send(f"{send_token}在哪")
    except discord.Forbidden:
        pass

#main
if __name__ == "__main__":
    token = os.getenv("DISCORD_TOKEN")
    if not token:
        raise RuntimeError("Set DISCORD_TOKEN environment variable.")
    bot.run(token)