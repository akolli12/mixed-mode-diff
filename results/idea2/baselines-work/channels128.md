# Test-split work, channels N = 128 (16 instances × 9 levels)

Score = mean log10 work in matvec equivalents (lower is better), all timed on one machine.

| Method | Score | Iterations only | Cost per iteration | Prepare + setup | Median iterations (0 / 4 / 8) | Median work (0 / 4 / 8) | Unconverged |
|---|---|---|---|---|---|---|---|
| pilot-amg-channels128-precond-ours-sonnet | 2.429 | 1.259 | 11.1 | 46.4 | 10 / 20 / 27 | 167 / 287 / 372 | 0 |
| channels64-precond-score_only-r1 | 2.526 | 1.882 | 3.3 | 7.6 | 37 / 91 / 99 | 167 / 399 / 433 | 0 |
| channels64-precond-llm_only-sonnet-r3 | 2.561 | 1.863 | 3.8 | 9.8 | 39 / 84 / 98 | 199 / 417 / 487 | 0 |
| channels64-precond-llm_only-sonnet-r3 | 2.561 | 1.863 | 3.8 | 10.2 | 39 / 84 / 98 | 199 / 417 / 488 | 0 |
| channels64-precond-llm_only-sonnet-r1 | 2.571 | 1.726 | 3.6 | 124.9 | 31 / 56 / 66 | 267 / 384 / 427 | 0 |
| channels64-precond-llm_only-sonnet-r1 | 2.574 | 1.726 | 3.6 | 125.3 | 31 / 56 / 66 | 269 / 387 / 431 | 0 |
| channels64-precond-score_only-sonnet-r4 | 2.605 | 1.715 | 4.0 | 135.7 | 37 / 50 / 58 | 323 / 386 / 429 | 0 |
| channels64-precond-score_only-sonnet-r4 | 2.607 | 1.715 | 4.1 | 137.5 | 37 / 50 / 58 | 325 / 388 / 431 | 0 |
| AMG-PCG (Ruge-Stuben) | 2.623 | 1.076 | 24.9 | 108.2 | 6 / 13 / 14 | 264 / 445 / 471 | 0 |
| channels64-precond-ours-r2 | 2.640 | 1.427 | 8.8 | 169.6 | 18 / 28 / 32 | 346 / 440 / 479 | 0 |
| AMG-PCG (smoothed aggregation) | 2.677 | 1.339 | 16.6 | 80.2 | 9 / 26 / 40 | 239 / 530 / 794 | 0 |
| channels64-precond-ours-sonnet-r3 | 2.703 | 1.497 | 9.5 | 171.9 | 20 / 34 / 38 | 382 / 534 / 566 | 0 |
| channels64-precond-llm_only-sonnet-r4 | 2.707 | 1.505 | 9.7 | 164.6 | 20 / 35 / 39 | 378 / 538 / 581 | 0 |
| channels64-precond-llm_only-sonnet-r2 | 2.709 | 1.519 | 9.5 | 160.6 | 22 / 36 / 40 | 392 / 534 / 586 | 0 |
| channels64-precond-ours-sonnet-r3 | 2.710 | 1.497 | 9.7 | 173.8 | 20 / 34 / 38 | 387 / 542 / 574 | 0 |
| channels64-precond-llm_only-sonnet-r2 | 2.710 | 1.519 | 9.5 | 162.1 | 22 / 36 / 40 | 393 / 535 / 588 | 0 |
| channels64-precond-ours-sonnet-r1 | 2.711 | 1.604 | 4.7 | 281.9 | 24 / 41 / 48 | 418 / 514 / 557 | 0 |
| channels64-precond-score_only-sonnet-r5 | 2.713 | 1.515 | 9.6 | 164.8 | 20 / 34 / 38 | 377 / 525 / 572 | 0 |
| channels64-precond-score_only-sonnet-r5 | 2.713 | 1.515 | 9.6 | 164.4 | 20 / 34 / 38 | 376 / 525 / 573 | 0 |
| channels64-precond-llm_only-sonnet-r4 | 2.714 | 1.505 | 9.7 | 171.1 | 20 / 35 / 39 | 386 / 547 / 590 | 0 |
| channels64-precond-score_only-sonnet-r3 | 2.716 | 1.497 | 9.5 | 185.8 | 20 / 34 / 38 | 396 / 544 / 586 | 0 |
| channels64-precond-ours-sonnet-r4 | 2.718 | 1.432 | 11.1 | 187.2 | 15 / 28 / 33 | 368 / 525 / 585 | 0 |
| channels64-precond-ours-sonnet-r4 | 2.719 | 1.432 | 11.0 | 190.5 | 15 / 28 / 33 | 371 / 527 / 587 | 0 |
| channels64-precond-ours-sonnet-r1 | 2.725 | 1.604 | 4.8 | 294.5 | 24 / 41 / 48 | 433 / 531 / 574 | 0 |
| channels64-precond-score_only-sonnet-r3 | 2.725 | 1.497 | 9.6 | 194.7 | 20 / 34 / 38 | 406 / 555 / 597 | 0 |
| channels64-precond-ours-sonnet-r2 | 2.731 | 1.516 | 9.8 | 177.6 | 20 / 34 / 38 | 395 / 546 / 595 | 0 |
| channels64-precond-ours-r3 | 2.780 | 1.555 | 10.0 | 195.0 | 20 / 36 / 40 | 414 / 595 / 628 | 0 |
| channels64-precond-llm_only-r5 | 2.833 | 1.251 | 22.1 | 268.6 | 17 / 17 / 17 | 661 / 661 / 661 | 0 |
| channels64-precond-score_only-r2 | 2.836 | 1.317 | 21.8 | 199.9 | 13 / 20 / 24 | 496 / 667 / 735 | 0 |
| channels64-precond-llm_only-sonnet-r5 | 2.853 | 1.662 | 9.4 | 230.7 | 32 / 50 / 58 | 563 / 750 / 833 | 0 |
| channels64-precond-llm_only-sonnet-r5 | 2.853 | 1.662 | 9.4 | 231.0 | 32 / 50 / 58 | 564 / 751 / 834 | 0 |
| channels64-precond-ours-sonnet-r5 | 2.868 | 1.498 | 6.5 | 497.4 | 20 / 34 / 38 | 647 / 751 / 781 | 0 |
| channels64-precond-ours-sonnet-r5 | 2.869 | 1.498 | 6.5 | 500.4 | 20 / 34 / 38 | 649 / 754 / 784 | 0 |
| channels64-precond-ours-sonnet-r2 | 2.870 | 1.516 | 9.9 | 375.4 | 20 / 34 / 38 | 593 / 745 / 794 | 0 |
| channels64-precond-score_only-sonnet-r1 | 2.877 | 1.498 | 6.4 | 516.7 | 20 / 34 / 38 | 664 / 767 / 797 | 0 |
| channels64-precond-score_only-sonnet-r1 | 2.892 | 1.498 | 6.3 | 544.0 | 20 / 34 / 38 | 691 / 793 / 823 | 0 |
| channels64-precond-score_only-r5 | 2.928 | 1.356 | 27.3 | 194.8 | 14 / 24 / 28 | 591 / 861 / 988 | 0 |
| channels64-precond-llm_only-r3 | 2.931 | 1.582 | 20.4 | 32.9 | 25 / 42 / 48 | 569 / 944 / 1073 | 0 |
| channels64-precond-ours-r4 | 2.939 | 1.472 | 13.4 | 408.5 | 15 / 28 / 34 | 625 / 812 / 892 | 2 |
| channels64-precond-ours-r1 | 2.942 | 2.060 | 3.7 | 323.6 | 63 / 132 / 154 | 621 / 946 / 1049 | 0 |
| channels64-precond-llm_only-r1 | 2.962 | 2.205 | 4.2 | 72.4 | 84 / 185 / 196 | 511 / 1039 / 1100 | 1 |
| channels64-precond-ours-r5 | 2.980 | 1.450 | 22.4 | 282.4 | 19 / 28 / 31 | 727 / 937 / 1008 | 0 |
| channels64-precond-score_only-sonnet-r2 | 3.076 | 1.496 | 6.5 | 949.9 | 20 / 34 / 38 | 1099 / 1204 / 1234 | 0 |
| channels64-precond-score_only-sonnet-r2 | 3.078 | 1.496 | 6.4 | 956.4 | 20 / 34 / 38 | 1105 / 1209 / 1239 | 0 |
| channels64-precond-llm_only-r2 | 3.104 | 2.527 | 2.7 | 18.1 | 209 / 367 / 387 | 796 / 1385 / 1459 | 3 |
| channels64-precond-score_only-r3 | 3.110 | 1.719 | 23.1 | 25.8 | 32 / 58 / 64 | 796 / 1422 / 1555 | 0 |
| SGS-PCG | 3.382 | 2.678 | 4.1 | 0.0 | 147 / 377 / 1760 | 744 / 1908 / 8907 | 33 |
| channels64-precond-score_only-r4 | 3.605 | 2.000 | 33.0 | 595.6 | 59 / 110 / 124 | 2604 / 4339 / 4799 | 0 |
| Jacobi-PCG | 3.621 | 3.595 | 0.1 | 0.0 | 383 / 3085 / 50000 | 407 / 3280 / 53149 | 127 |
| channels64-precond-llm_only-r4 | 3.812 | 2.769 | 9.5 | 220.9 | 160 / 434 / 1851 | 1893 / 4752 / 19573 | 43 |
| tuned starting program | 4.126 | 3.595 | 2.4 | 0.1 | 383 / 3085 / 50000 | 1303 / 10493 / 170043 | 127 |
