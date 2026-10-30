# Lecture 03 Activity: Notes
Name: Neil Anthony Balbutin Student ID: 2023-0783

## My photos (Parts 0 to 6)
How many photos, and what each shows (one line each):
- Coin Purse
- Screw Driver
- Tablet
- Watch

## My dataset (Part 7)
Categories: Spoon vs.Fork
Photos per category: 20 and 20
How I took them (places, backgrounds, lighting, angles): Around my housem with each category having the same position for each angles
Final validation accuracy: transfer 40% (2562 parameters) from scratch 30% (23714 parameters)

## My kernel (Part 2c)
The numbers, and what it detects:
[[-2, -1,  0],
 [-1,  1,  1],
 [ 0,  1,  2]]
Diagonal Edges and Emboss Effect: This kernel detects high-contrast boundary changes along the diagonal axis running from the top-left to the bottom-right. 
How it works: By placing negative coefficients (-2 and -1) in the top-left region and positive coefficients (+1 and +2) in the bottom-right, it calculates a weighted difference between opposing diagonal halves of each 3×3 image patch. 
Visual output: When applied to flat or uniform regions, the weights sum to exactly 0 (since -2 - 1 - 1 + 1 + 1 + 1 + 2 = 0), producing a neutral gray. Along diagonal boundaries, however, it creates bright highlights on one side of the edge and deep shadows on the other side, producing a striking 3D embossed/relief effect.

## AI and outside help
I used Google Gemini for grammar checking, formatting, and paraphrasing sentences.