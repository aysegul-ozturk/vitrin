# Search labelling guidelines

Grades used in `eval/search_judgments.csv`:

| Grade | Meaning |
|---|---|
| 2 | What the query is after |
| 1 | Related but not the target |
| 0 | Not relevant |

## Rules by query type

**Specific game ("red dead redemption 2", "the last of us part 2")**
- 2: the game itself in any edition, region, physical or digital, renewed; any bundle that contains the game, including console bundles (revised after the human audit: the buyer does get the game).
- 1: DLC, season passes, in-game currency; steelbook or case only; themed accessories and merchandise; other games in the same series.
- 0: unrelated products.

**Series name shared by several games ("god of war ps4", "call of duty modern warfare", "spider-man ps5")**
- 2: any game of that series on the requested platform, e.g. God of War 3 Remastered counts for "god of war ps4".
- 1 and 0 as above.

**Game + platform ("elden ring ps5", "fifa 22 xbox series x")**
- 2: the game on that platform.
- 1: the same game on another platform, plus everything that is 1 for specific games.

**Accessory or hardware ("ps4 controller charger", "switch pro controller")**
- 2: that kind of item for the requested platform, any brand, including third-party "compatible" items. Bundles where the item is the main part (mouse + mouse pad) count.
- 1: a different accessory for the same item or platform (a case for the controller, a skin, a charger when a controller was asked for); the right item for an older or different platform when one was named; combos where the item is a minor part (keyboard + mouse combo for "gaming mouse").
- 0: unrelated items, even for the same platform.
- A query naming a console family without a generation ("xbox wireless headset") accepts any generation; one naming a generation ("xbox series x") does not.

**Genre or need ("horror games", "co-op games for two players", "open world rpg")**
- 2: a video game that fits, on any platform.
- 1: a board or tabletop game that fits, related merchandise, games that only partly fit.
- Platform-specific genre queries ("fighting games switch"): genre accessories for another platform are 1, not 0 (revised after the audit).
- "open world" means a game marketed and played as open world; a non-linear 2D game does not count.
- 0: non-game items (books, posters) and games that do not fit.
- "racing game for kids": steering-wheel attachments are 1 (they are for racing games but are not a game).

**Misspellings and shorthand ("pokmon scarlet", "zelda botw")**
- Judge by what the user meant (Pokémon Scarlet, Breath of the Wild), not by the literal words. Products that only match a word ("Scarlet Red" consoles) are 0.

**Vague ("gift for 10 year old gamer")**
- 2: something a ten-year-old gamer would plausibly be happy to get (game hardware, gift cards, gaming-themed gifts).
- 1: gaming items that are a poor fit for the age (retro controllers, adult-oriented items).
- 0: non-gaming items.

## Notes

- Judgments were made from the title, store and first feature lines only.
- Duplicate listings of the same product get the same grade.
- In the first round (BM25 only) five queries had no grade-2 result in the top 10 (gran turismo 7, ps5 dualsense controller, racing game for kids, zelda botw, pokmon scarlet).

## Decisions added in round 2 (pool from all eight systems)

Cases the first rules did not cover, decided before the second audit:

- Listings with no usable information ("Wireless Controller", "Carrying Case", "Gaming Keyboard" with no details): 1, since they may or may not be what was asked.
- A platform-specific query and a product whose platform is unknown (e.g. "Grand Theft Auto V" with no platform for "gta 5 ps4"): 1.
- "vr headset games": VR games (PlayStation VR titles, VR Karts) count as 2 alongside gaming VR headsets; phone-holder VR goggles stay 1.
- "nintendo switch carrying case": cases for the Switch Lite count as 2 (Switch family, no model named).
- Charging cables and wall adapters count as chargers for "ps4 controller charger" and "nintendo ds lite charger"; chargers for other handhelds (3DS, DSi) are 1.
- Bundles where the target is clearly the smaller part (a Switch Lite with a microSD card for "memory card for switch", Joy-Cons with a charging dock for "joy-con charging dock"): 1.
- Unrelated items that only share a word with the query (a "Ring" accessory for "elden ring ps5", "Scarlet Nexus" for "pokmon scarlet", "God Wars" for "god of war ps4"): 0.
- Event Pokémon codes for other games: 0. Pokémon trading cards: 1.
- Holders and hooks for headsets: 0; a carrying case made for a headset: 1.

## Decisions added in round 3 (holdout pool, step 11)

The holdout set has query kinds the first 47 did not. Decided before
labelling and before any holdout result:

- Retro hardware ("gamecube controller", "sega genesis mini"): 2 the item,
  including renewed and third-party replicas; 1 games or accessories for that
  system and other mini consoles; 0 otherwise. "n64 games", "playstation 1
  games": 2 games for that system; 1 its consoles and accessories.
- Attribute queries ("wired controller for nintendo switch", "silent
  mechanical keyboard"): 2 the item type with the attribute; 1 the item type
  when the attribute is missing or cannot be told from the listing; 0 another
  item type. Prices are not shown to the labeller, so price words ("cheap",
  "under 20 dollars") are not checked.
- "games like X", "something like minecraft": 2 games in the same genre or
  style, including other games of the series; 1 the named game itself (the
  user has it) and loosely related games; 0 non-games.
- Need-based vague queries ("relaxing game after work", "game for a long
  flight", "a game to play with my girlfriend", "games to improve reflexes"):
  2 a game that clearly fits the need (cozy, portable, co-op, fast-paced);
  1 a game that fits only partly, or gaming hardware that supports the need
  (a travel case for a long flight); 0 non-gaming items.
- Gift queries ("stocking stuffer for gamers", "cheap gift for nintendo
  fan"): 2 small gaming items, gift cards, merchandise, games for the named
  fan; 1 large hardware (consoles) and items for another fan base; 0
  non-gaming items.
- Setup queries ("upgrade my gaming setup"): 2 peripherals and setup
  hardware (monitors, headsets, keyboards, chairs, lights, stands); 1 games;
  0 non-gaming items.
- Problem queries ("my kid broke his controller", "something to keep my
  controller charged"): 2 what solves it (a controller; chargers, docks,
  battery packs, charging cables); 1 related parts and accessories; 0
  otherwise.
- Queries naming a group of people ("ps4 games for girls", "games for
  someone new to gaming"): no assumptions about the group's taste; 2 games for
  the named platform (or any accessible game), 1 accessories, 0 otherwise.
- "best games of all time", "long game with a good story", "competitive
  online game", "scary game": 2 games widely known to fit; 1 games that fit
  partly; 0 non-games.

## Revision history

1. First pass: 460 judgments made with an LLM from `eval/search_pool.csv`.
2. Human audit of 51 random judgments (`eval/search_audit.csv`): exact agreement 63%, relevant-vs-not 94%. Most disagreements were the human grading 2 where the LLM graded 1.
3. Rules revised after discussing the disagreements: console bundles containing the game became 2; genre accessories for the wrong platform became 1; Dex dropped to 0 for "open world rpg". Accessories of the searched item (a charger for "ps5 dualsense controller", a decal for "zelda botw") stay 1 on purpose: if they counted as the target, the metric could not see the main BM25 failure, accessories outranking the product itself. 27 judgments changed. Agreement with the same 51 human grades is now 75% exact and 100% relevant-vs-not.

4. Round 2: 1,356 new results from the dense, CLIP, fusion, hybrid and popularity systems were labelled with the same rules plus the round-2 decisions above (787 grade 2, 458 grade 1, 111 grade 0). The second human audit samples only these new judgments, so its agreement rate is not biased by the earlier rule revision.

5. Round 3 (step 11): 5,830 results for the 153 holdout queries, labelled in
   a chat session with the rules above, including the round-3 decisions. Audit
   round 3 samples only these.

Because the rules were revised after seeing the audit, the 75% is optimistic. A fresh audit on judgments the human has not seen yet (`python -m eval.audit_labels` skips already audited pairs) gives an unbiased estimate.
