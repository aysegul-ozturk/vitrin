# Search labelling guidelines

Grades used in `eval/search_judgments.csv`:

| Grade | Meaning |
|---|---|
| 2 | What the query is after |
| 1 | Related but not the target |
| 0 | Not relevant |

## Rules by query type

**Specific game ("red dead redemption 2", "the last of us part 2")**
- 2: the game itself in any edition, region, physical or digital, renewed; a game-only bundle that contains it (e.g. a two-game pack).
- 1: console bundles that include the game (the console is the main item); DLC, season passes, in-game currency; steelbook or case only; themed accessories and merchandise; other games in the same series.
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
- Five queries have no grade-2 result in the BM25 top 10 (gran turismo 7, ps5 dualsense controller, racing game for kids, zelda botw, pokmon scarlet); these are the clearest BM25 failures.
