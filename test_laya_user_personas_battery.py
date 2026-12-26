"""
test_laya_user_personas_battery.py
==================================
Live verification of Laya System 1 decision engine on 4 diverse
User + Hotel + Interaction joint states.
"""

import os
import sys
import json
import time
import laya

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def main():
    print("=" * 85)
    print("  LAYA SYSTEM 1 INFERENCE BATTERY: USER + HOTEL INTERACTION DYNAMICS")
    print("=" * 85)

    agent = laya.load('convaiinnovations/laya', device='cpu')

    # 4 Real-world Interaction States testing User Sensitivity vs Hotel Quality
    scenarios = [
        {
            "id": "Case 1: Tough Executive at Budget Motel (Service Failure)",
            "state": {
                "user_persona": "Strict corporate executive, historical rating average 3.1 stars, intolerant of poor service.",
                "hotel_profile": "Budget airport motel, $85/night, basic amenities.",
                "stay_experience": "Arrived late at night. No hot water in the shower, AC was buzzing loudly, clerk was unhelpful."
            }
        },
        {
            "id": "Case 2: Easygoing Backpacker at the SAME Budget Motel",
            "state": {
                "user_persona": "Budget backpacker, historical rating average 4.6 stars, values low price and convenience.",
                "hotel_profile": "Budget airport motel, $85/night, basic amenities.",
                "stay_experience": "Needed a cheap bed before a 6 AM flight. Room was basic but bed was clean, quick check-in, saved money."
            }
        },
        {
            "id": "Case 3: Luxury Honeymooners at 5-Star Bali Resort",
            "state": {
                "user_persona": "Anniversary vacationers, historical rating average 4.5 stars, seeking premium experience.",
                "hotel_profile": "5-star luxury oceanfront resort, $480/night, private villas and spa.",
                "stay_experience": "Breathtaking cliffside ocean views, private infinity pool, champagne on arrival, exceptional concierge service."
            }
        },
        {
            "id": "Case 4: Balanced Family Vacation (Solid 4★ Stay with Minor Friction)",
            "state": {
                "user_persona": "Family with two young children, historical rating average 3.8 stars, values location and space.",
                "hotel_profile": "Mid-tier downtown hotel, $175/night, family suites.",
                "stay_experience": "Fantastic location two blocks from the museum. Room was spacious and clean. Breakfast buffet was crowded and wifi was slow, but overall very good stay."
            }
        }
    ]

    questions = {
        'disaster': {
            'type': 'noul',
            'instructions': 'Given the user profile and experience, will this stay result in a complaint disaster?'
        },
        'rating': {
            'type': 'choice',
            'instructions': 'What star rating will this specific user give for this stay?',
            'criteria': ['1 star', '2 stars', '3 stars', '4 stars', '5 stars']
        }
    }

    states = [s['state'] for s in scenarios]
    t0 = time.time()
    batch_results = agent.predict_batch(states, questions)
    elapsed = time.time() - t0

    print(f"\nInference completed in {elapsed:.2f}s ({elapsed / len(scenarios):.2f}s per decision).\n")

    star_vals = [1.0, 2.0, 3.0, 4.0, 5.0]

    for sc, res in zip(scenarios, batch_results):
        print("-" * 85)
        print(f"SCENARIO: {sc['id']}")
        print(f"User:  {sc['state']['user_persona']}")
        print(f"Hotel: {sc['state']['hotel_profile']}")
        print(f"Stay:  {sc['state']['stay_experience']}")
        print()

        ans = res['answers']
        p_disaster = ans['disaster']['noul']
        conf_disaster = ans['disaster']['confidence']
        
        rating_info = ans['rating']
        pred_choice = rating_info['choice']
        probs = rating_info['probabilities']
        
        # Calculate expected star value
        p_vec = [probs[f"{i} star" if i==1 else f"{i} stars"] for i in range(1, 6)]
        ev = sum(p * v for p, v in zip(p_vec, star_vals))

        print(f"  -> P(Disaster): {p_disaster:.4f} (Confidence: {conf_disaster:.2f})")
        print(f"  -> Predicted Star Choice: {pred_choice}")
        print(f"  -> Star Probability Distribution:")
        print(f"     1★: {p_vec[0]:.4f} | 2★: {p_vec[1]:.4f} | 3★: {p_vec[2]:.4f} | 4★: {p_vec[3]:.4f} | 5★: {p_vec[4]:.4f}")
        print(f"  -> Model Expected Value (EV): {ev:.2f}★")

    print("=" * 85)

if __name__ == "__main__":
    main()
