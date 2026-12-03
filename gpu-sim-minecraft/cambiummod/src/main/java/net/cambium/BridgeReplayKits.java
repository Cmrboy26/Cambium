package net.cambium;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import java.util.List;

final class BridgeReplayKits {
	record Display(String item, int count) {}

	private final BridgeKit[] kits = new BridgeKit[2];
	private final int[] initialBlocks = new int[2];
	private final int[] blocks = {-1, -1};

	BridgeReplayKits(JsonObject bridge, List<JsonObject> loadouts) {
		JsonElement definitions = bridge.get("kits");
		if (definitions == null) return;
		if (!definitions.isJsonArray() || definitions.getAsJsonArray().size() != 2) {
			throw new IllegalArgumentException("Bridge replay kits must be an array of two kit descriptors");
		}
		JsonArray entries = definitions.getAsJsonArray();
		for (int actor = 0; actor < 2; actor++) {
			JsonElement entry = entries.get(actor);
			if (!entry.isJsonObject()) throw new IllegalArgumentException("Invalid Bridge replay kit for actor " + actor + ": expected an object");
			JsonObject definition = entry.getAsJsonObject();
			if (!definition.has("slots") || !definition.get("slots").isJsonArray()) {
				throw new IllegalArgumentException("Invalid Bridge replay kit for actor " + actor + ": slots must be an array");
			}
			try {
				kits[actor] = new BridgeKit(definition, loadouts.get(actor));
				initialBlocks[actor] = SimulationContract.integer(definition.get("blocks"));
				blocks[actor] = initialBlocks[actor];
			} catch (IllegalArgumentException error) {
				throw new IllegalArgumentException("Invalid Bridge replay kit for actor " + actor + ": " + error.getMessage(), error);
			}
		}
	}

	void apply(ReplayTrace.Frame frame) {
		if (frame.tick() == 0) return;
		JsonObject bridge = frame.bridge();
		for (int actor = 0; actor < 2; actor++) {
			if (kits[actor] == null) continue;
			boolean placed = bridge.getAsJsonArray("placed").get(actor).getAsBoolean();
			boolean recordedPlacement = false;
			for (JsonElement element : bridge.getAsJsonArray("terrain_edits")) {
				JsonObject edit = element.getAsJsonObject();
				if (edit.get("player").getAsInt() == actor && edit.get("action").getAsString().equals("place")) {
					recordedPlacement = true;
				}
			}
			if (placed != recordedPlacement || placed && blocks[actor] <= 0) blocks[actor] = -1;
			else if (placed) blocks[actor]--;
			if (bridge.get("round_reset").getAsBoolean() || bridge.getAsJsonArray("respawn").get(actor).getAsBoolean()) {
				blocks[actor] = initialBlocks[actor];
			}
		}
	}

	Display display(ReplayTrace.Actor actor) {
		int index = actor.id();
		if (index < 0 || index >= 2 || kits[index] == null || actor.weapon_slot() < 0
				|| !actor.weapon().equals("minecraft:air")) return null;
		return switch (kits[index].slot(actor.weapon_slot())) {
			case "pickaxe" -> new Display(kits[index].pickaxeItemId(), 1);
			case "blocks" -> blocks[index] > 0
					? new Display(index == 0 ? "minecraft:blue_wool" : "minecraft:red_wool", blocks[index]) : null;
			default -> null;
		};
	}
}
