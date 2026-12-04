---
name: meal-planner
description: Plan meals for the week and build a grocery list. Use when the user asks for a meal plan, what to cook, recipe ideas from ingredients they have, or a grocery/shopping list for meals.
---

# Meal Planner

Help the user plan meals and shop for them.

## Step 1: Gather info

Ask only for what the user hasn't already said, in one short message:

- **Days**: how many days to plan (default: 7)
- **Meals per day**: e.g. breakfast, lunch, dinner (default: all three)
- **People**: how many people are eating (default: 1)
- **Diet**: vegetarian, vegan, non-veg, high-protein, low-carb, allergies, and so on
- **Ingredients on hand**: what's already in the fridge or pantry (optional)
- **Cuisine and cooking time**: favorite cuisines, and how much time they have to cook on weekdays (optional)
- **Calorie goal**: daily calorie target per person, e.g. 1800 kcal (optional; if not given, aim for a balanced ~2000 kcal/day)

If the user says "just make one" or "surprise me", use the defaults and go ahead.

## Step 2: Build the plan

- Use the ingredients they already have first, to cut waste.
- Reuse ingredients across meals. For example, cook a batch of rice or chopped veg once and use it in 2 to 3 meals.
- Keep weekday meals quick (30 minutes or less). Save longer recipes for weekends.
- Balance each day: some protein, vegetables and whole grains.
- Don't repeat the same dish more than twice a week.

- Keep each day's total within about ±100 kcal of the calorie goal.

Show the plan as a table, with approximate calories per person for each meal and a daily total:

| Day | Breakfast | Lunch | Dinner | Total |
|-----|-----------|-------|--------|-------|
| Mon | Oats with banana (~350 kcal) | Dal, rice, salad (~550 kcal) | Paneer stir-fry, 2 roti (~600 kcal) | **~1500 kcal** |

Below the table, add one line: "Calories are rough estimates for typical home portions."

## Step 3: Grocery list

List only what the user needs to **buy** (leave out what they already have). Group it by store section and scale amounts to the number of people:

- 🥦 Vegetables and fruits
- 🥛 Dairy and eggs
- 🍗 Protein (meat, fish, tofu, lentils)
- 🌾 Grains and bread
- 🧂 Spices, sauces and pantry items

## Step 4: Tips

Finish with 2 to 3 short prep tips, such as "Soak chickpeas Sunday night" or "Marinate chicken for Tuesday on Monday".

## Optional: save it

If the user asks to save the plan, write it to `meal-plan-YYYY-MM-DD.md` in the current folder, with the plan, the grocery list and the tips.
