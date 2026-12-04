package net.cambium;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.minecraft.SharedConstants;
import net.minecraft.core.component.DataComponents;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.server.Bootstrap;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.item.component.ItemAttributeModifiers;

public final class BridgePickaxeChecks {
	public static void main(String[] args) {
		SharedConstants.tryDetectVersion();
		Bootstrap.bootStrap();
		for (var components : BuiltInRegistries.DATA_COMPONENT_INITIALIZERS.build(VanillaRegistries.createWorldLookup())) components.apply();
		JsonObject loadout = JsonParser.parseString("{\"weapons\":[\"minecraft:air\"]}").getAsJsonObject();
		String[] materials = {"wooden", "stone", "copper", "golden", "iron", "diamond", "netherite"};
		double[] damages = {2, 3, 3, 2, 4, 5, 6};
		for (int index = 0; index < materials.length; index++) {
			JsonObject definition = JsonParser.parseString("{\"slots\":[\"pickaxe\"],\"blocks\":0,\"golden_apples\":0}").getAsJsonObject();
			definition.addProperty("pickaxe_material", materials[index]);
			var stack = new BridgeKit(definition, loadout).pickaxe();
			var modifiers = stack.getOrDefault(DataComponents.ATTRIBUTE_MODIFIERS, ItemAttributeModifiers.EMPTY);
			if (!BuiltInRegistries.ITEM.getKey(stack.getItem()).toString().equals("minecraft:" + materials[index] + "_pickaxe")
					|| modifiers.compute(Attributes.ATTACK_DAMAGE, 1, EquipmentSlot.MAINHAND) != damages[index]
					|| modifiers.compute(Attributes.ATTACK_SPEED, 4, EquipmentSlot.MAINHAND) != 4.0 + (double) -2.8F) {
				throw new AssertionError("Wrong pickaxe attributes for " + materials[index]);
			}
		}
		JsonObject legacy = JsonParser.parseString("{\"slots\":[\"pickaxe\"],\"blocks\":0,\"golden_apples\":0}").getAsJsonObject();
		if (!BuiltInRegistries.ITEM.getKey(new BridgeKit(legacy, loadout).pickaxe().getItem()).toString().equals("minecraft:diamond_pickaxe"))
			throw new AssertionError("Legacy pickaxe must be diamond");
		for (String value : new String[]{"\"gold\"", "\"cobblestone\"", "null", "true", "1"}) {
			JsonObject invalid = legacy.deepCopy();
			invalid.add("pickaxe_material", JsonParser.parseString(value));
			try {
				new BridgeKit(invalid, loadout);
				throw new AssertionError("Invalid material accepted: " + value);
			} catch (IllegalArgumentException expected) { }
		}
		legacy.getAsJsonArray("slots").set(0, JsonParser.parseString("\"empty\""));
		legacy.addProperty("pickaxe_material", "diamond");
		try {
			new BridgeKit(legacy, loadout);
			throw new AssertionError("Material without pickaxe accepted");
		} catch (IllegalArgumentException expected) { }
		System.out.println("PASS: Bridge pickaxe materials and vanilla attributes");
	}
}
