# TripAdvisor Multi-Criteria Dataset Inspector

This document presents a structured view of the **PrefLib 00040** dataset records, contrasting the raw numerical ratings in `00040-00000001.dat` with the corresponding review texts in `00040-00000002.dat` ([PrefLib Source](https://preflib.github.io/PrefLib-Jekyll/dataset/00040) | [Interactive HTML Explorer](dataset_explorer.html)).

---

## 1. Selected Real Records Comparison Table

| Row | Hotel ID | User ID | Price | Loc | Overall | Value | Rooms | Location | Clean | Desk | Service | Business | Contains `-1`? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | `100504` | `selizabethm` | \$302 | Seattle | **5★** | 4 | 5 | 5 | 5 | 5 | 5 | **`-1`** | **YES** (Discarded by paper) |
| **#2** | `100504` | `IndieLady` | \$302 | Seattle | **4★** | 5 | 4 | 5 | 4 | 5 | 5 | **`-1`** | **YES** (Discarded by paper) |
| **#3** | `100504` | `Hilobb` | \$302 | Seattle | **4★** | 4 | 4 | 3 | 4 | 5 | **`-1`** | 4 | **YES** (Discarded by paper) |
| **#4** | `100504` | `Chiantigirl24`| \$302 | Seattle | **5★** | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **NO** (Retained by paper) |
| **#9,603**| `113927` | `NancyMorroBayCa`|\$64| San Fran| **1★** | 1 | 1 | 2 | 2 | 1 | 1 | 1 | **NO** (Retained by paper) |
| **#35,121**| `188729`| `HeavyTraveller73`|\$1,438| Paris| **5★** | 5 | 5 | 5 | 5 | 5 | 5 | 5 | **NO** (Retained by paper) |

---

## 2. Granular Record Analysis

### Record #1: The Vacationing Parent (`selizabethm`)
* **Hotel:** `100504` (Hotel Monaco Seattle) &bull; **Nightly Rate:** \$302
* **Numerical Vector:** `[Overall: 5, Value: 4, Rooms: 5, Loc: 5, Clean: 5, Desk: 5, Serv: 5, Bus: -1]`
* **Matching Review Text:**
  > *"Wonderful time- even with the snow! What a great experience! From the goldfish in the room (which my daughter loved) to the fact that the valet parking staff who put on my chains on for me it was fabulous. The staff was attentive and went above and beyond to make our stay enjoyable..."*
* **The Takeaway:** Notice that because she was a mother vacationing with her daughter, she had no use for business center facilities and left `Business = -1`. The paper's approach discarded this entire interaction.

---

### Record #3: The Anniversary Couple (`Hilobb`)
* **Hotel:** `100504` (Hotel Monaco Seattle) &bull; **Nightly Rate:** \$302
* **Numerical Vector:** `[Overall: 4, Value: 4, Rooms: 4, Loc: 3, Clean: 4, Desk: 5, Serv: -1, Bus: 4]`
* **Matching Review Text:**
  > *"Nice hotel; expensive parking. We got a good deal to stay at this hotel for our anniversary. We arrived late in the evening; and we took the advice of previous reviews and did the valet parking. Check in was very quick and easy... Location is great... Overall a nice experience; except for having to pay $40 for parking one night!"*
* **The Takeaway:** Notice `Service = -1` (they arrived late and didn't use maid/room service). Again discarded by the paper's filter.

---

### Record #35,121: The Palace Hotel Luxury Guest (`HeavyTraveller73`)
* **Hotel:** `188729` (Le Bristol Paris) &bull; **Nightly Rate:** \$1,438
* **Numerical Vector:** `[Overall: 5, Value: 5, Rooms: 5, Loc: 5, Clean: 5, Desk: 5, Serv: 5, Bus: 5]`
* **Matching Review Text:**
  > *"Stellar Hotel. Le Bristol Paris is an elegant hotel with great service. I got early check-in; room upgrade and a bottle of Sancerre Grand Cuvee packed in a wooden box with a greeting card from the hotel's manager. Everybody in the hotel was very helpful and accommodating... Hotel is pricey but worth every euro. Highly recommended."*
* **The Takeaway:** Shows unconstrained economic utility. Personal touch and champagne drove a perfect score across all 7 aspects.

---

### Record #9,603: Budget Family Travesty (`NancyMorroBayCa`)
* **Hotel:** `113927` &bull; **Nightly Rate:** \$64 (San Francisco)
* **Numerical Vector:** `[Overall: 1, Value: 1, Rooms: 1, Loc: 2, Clean: 2, Desk: 1, Serv: 1, Bus: 1]`
* **Matching Review Text:**
  > *"What a bad place to stay ; go spend it somewhere else!!!! I booked two nights and two rooms for my 2 sisters and our 78 year old mother for two nights. We also had three small children..."*
* **The Takeaway:** At \$64/night with elderly family and young children, failure of basic hygiene and courtesy caused an immediate collapse to minimum 1-star ratings.
