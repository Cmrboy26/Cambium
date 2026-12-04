package net.cambium;

import java.util.Map;

final class BridgeDescriptorRegistry {
	static final Map<Integer, String> HASHES = Map.ofEntries(
			Map.entry(1, "d708928f0009e2176270447a1bd327edb265ed66fb5ae4ba964c66ab21196380"),
			Map.entry(2, "6c073518d3c85671184a0120166926af19cae9335bf7c43eee0df18c7d495201"),
			Map.entry(3, "1e51cb9cb9abde061619a3fe9acfa43c00825048f022643b2253e9acdf14f658"),
			Map.entry(4, "852779cea97c97730cc13df3aea094ed169dfc3e54604dc60d07376d5bdbcaf4"),
			Map.entry(5, "a15846d55194366a4bf51f78f5f89d0dbbaa78e5f125f28b548d641102348c44"));
	private BridgeDescriptorRegistry() {}
}
