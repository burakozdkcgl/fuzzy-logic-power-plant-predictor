// Auto-generated from project/app.py — precomputed fuzzy model parameters
window.CCPP_MODEL_DATA = {
  "dataset": {
    "name": "UCI Combined Cycle Power Plant (ID 294)",
    "trainCount": 6668,
    "testCount": 2859
  },
  "mfConfig": {
    "AT": {
      "universe": [
        1.0,
        38.0
      ],
      "unit": "\u00b0C",
      "terms": {
        "Low": [
          "trap",
          [
            1.0,
            1.0,
            13.67,
            20.52
          ]
        ],
        "Medium": [
          "tri",
          [
            13.67,
            20.52,
            25.61
          ]
        ],
        "High": [
          "trap",
          [
            20.52,
            25.61,
            38.0,
            38.0
          ]
        ]
      }
    },
    "AP": {
      "universe": [
        992.0,
        1034.0
      ],
      "unit": "hPa",
      "terms": {
        "Low": [
          "trap",
          [
            992.0,
            992.0,
            1009.12,
            1012.9
          ]
        ],
        "Medium": [
          "tri",
          [
            1009.12,
            1012.9,
            1017.17
          ]
        ],
        "High": [
          "trap",
          [
            1012.9,
            1017.17,
            1034.0,
            1034.0
          ]
        ]
      }
    },
    "RH": {
      "universe": [
        26.0,
        100.0
      ],
      "unit": "%",
      "terms": {
        "Low": [
          "trap",
          [
            26.0,
            26.0,
            63.31,
            74.9
          ]
        ],
        "Medium": [
          "tri",
          [
            63.31,
            74.9,
            84.84
          ]
        ],
        "High": [
          "trap",
          [
            74.9,
            84.84,
            100.0,
            100.0
          ]
        ]
      }
    },
    "PE": {
      "universe": [
        420.0,
        496.0
      ],
      "unit": "MW",
      "terms": {
        "Very Low": [
          "trap",
          [
            420.0,
            420.0,
            435.75,
            443.93
          ]
        ],
        "Low": [
          "tri",
          [
            435.75,
            443.93,
            451.38
          ]
        ],
        "Medium": [
          "tri",
          [
            443.93,
            451.38,
            462.53
          ]
        ],
        "High": [
          "tri",
          [
            451.38,
            462.53,
            474.71
          ]
        ],
        "Very High": [
          "trap",
          [
            462.53,
            474.71,
            496.0,
            496.0
          ]
        ]
      }
    }
  },
  "ruleGrid": [
    [
      "Low",
      "Low",
      "Low"
    ],
    [
      "Low",
      "Low",
      "Medium"
    ],
    [
      "Low",
      "Low",
      "High"
    ],
    [
      "Low",
      "Medium",
      "Low"
    ],
    [
      "Low",
      "Medium",
      "Medium"
    ],
    [
      "Low",
      "Medium",
      "High"
    ],
    [
      "Low",
      "High",
      "Low"
    ],
    [
      "Low",
      "High",
      "Medium"
    ],
    [
      "Low",
      "High",
      "High"
    ],
    [
      "Medium",
      "Low",
      "Low"
    ],
    [
      "Medium",
      "Low",
      "Medium"
    ],
    [
      "Medium",
      "Low",
      "High"
    ],
    [
      "Medium",
      "Medium",
      "Low"
    ],
    [
      "Medium",
      "Medium",
      "Medium"
    ],
    [
      "Medium",
      "Medium",
      "High"
    ],
    [
      "Medium",
      "High",
      "Low"
    ],
    [
      "Medium",
      "High",
      "Medium"
    ],
    [
      "Medium",
      "High",
      "High"
    ],
    [
      "High",
      "Low",
      "Low"
    ],
    [
      "High",
      "Low",
      "Medium"
    ],
    [
      "High",
      "Low",
      "High"
    ],
    [
      "High",
      "Medium",
      "Low"
    ],
    [
      "High",
      "Medium",
      "Medium"
    ],
    [
      "High",
      "Medium",
      "High"
    ],
    [
      "High",
      "High",
      "Low"
    ],
    [
      "High",
      "High",
      "Medium"
    ],
    [
      "High",
      "High",
      "High"
    ]
  ],
  "mamdaniConsequents": [
    "High",
    "High",
    "High",
    "Very High",
    "High",
    "Very High",
    "High",
    "Very High",
    "Very High",
    "Medium",
    "Medium",
    "Low",
    "Medium",
    "Medium",
    "Medium",
    "Medium",
    "Medium",
    "Medium",
    "Very Low",
    "Very Low",
    "Very Low",
    "Low",
    "Low",
    "Low",
    "Low",
    "Low",
    "Very Low"
  ],
  "sugenoParams": [
    [
      -2.01739178,
      -0.62153278,
      -0.04289767,
      1123.89388148
    ],
    [
      -2.00879513,
      -0.66428799,
      -0.15586069,
      1178.96687175
    ],
    [
      -2.23970041,
      -0.06787589,
      -0.1572842,
      580.16286131
    ],
    [
      -2.62175005,
      -2.58714135,
      0.21086938,
      3115.31005234
    ],
    [
      -2.05708008,
      0.80118331,
      -0.25922249,
      -295.09687465
    ],
    [
      -2.14528489,
      -0.28743435,
      -0.1721278,
      805.05804723
    ],
    [
      -2.77649971,
      -0.01576709,
      -0.11310837,
      528.64573522
    ],
    [
      -2.3511375,
      -0.13387839,
      -0.21207192,
      652.79794825
    ],
    [
      -2.382039,
      -0.15222883,
      -0.34199397,
      685.35941359
    ],
    [
      -1.92506415,
      0.21089161,
      -0.36440693,
      303.36529966
    ],
    [
      -1.75112136,
      0.15777656,
      -0.4665456,
      362.017064
    ],
    [
      -2.45589815,
      0.2813171,
      -0.27357696,
      239.08489328
    ],
    [
      -3.03792211,
      1.2428407,
      -0.25919581,
      -726.45049893
    ],
    [
      -2.25338405,
      1.121943,
      0.01461886,
      -637.16583144
    ],
    [
      -1.82199339,
      1.67086061,
      -0.07666073,
      -1199.71888498
    ],
    [
      -2.77191133,
      0.18421872,
      -0.359782,
      347.18453209
    ],
    [
      -0.98807412,
      0.01498091,
      -0.07523587,
      462.60207916
    ],
    [
      -1.13437213,
      1.13345641,
      -0.15503179,
      -669.61718382
    ],
    [
      -1.1966653,
      0.26456113,
      -0.09574691,
      209.29388981
    ],
    [
      -1.12578367,
      0.25307485,
      0.03717125,
      208.90127188
    ],
    [
      -1.14623438,
      0.43673556,
      0.01574896,
      22.61304284
    ],
    [
      -1.56301307,
      -0.60812899,
      -0.03968662,
      1101.5614824
    ],
    [
      -2.2344103,
      1.94649361,
      -0.32024025,
      -1450.86015148
    ],
    [
      -1.82615992,
      -0.65761294,
      -0.46478005,
      1189.75680462
    ],
    [
      -1.93604736,
      -0.78893008,
      0.03004989,
      1294.50524426
    ],
    [
      -2.35782182,
      -0.69155978,
      -0.90630431,
      1267.65623436
    ],
    [
      -2.1628681,
      -2.32812311,
      0.02910392,
      2852.4278437
    ]
  ],
  "sugenoAlpha": 0.1,
  "evalSummary": {
    "MAE": {
      "Mamdani": "6.7102 MW",
      "Sugeno": "3.5090 MW"
    },
    "RMSE": {
      "Mamdani": "8.5510 MW",
      "Sugeno": "4.5740 MW"
    },
    "R squared": {
      "Mamdani": "0.7537",
      "Sugeno": "0.9295"
    },
    "Average Execution Time": {
      "Mamdani": "0.0141 ms/sample",
      "Sugeno": "0.0006 ms/sample"
    }
  },
  "testSamples": [
    {
      "id": 1,
      "at": 31.93,
      "ap": 1006.9,
      "rh": 56.27,
      "actualPe": 425.14,
      "pyMamdani": 430.0219,
      "pySugeno": 432.0833
    },
    {
      "id": 2,
      "at": 30.02,
      "ap": 1010.52,
      "rh": 44.91,
      "actualPe": 429.84,
      "pyMamdani": 433.3632,
      "pySugeno": 437.1242
    },
    {
      "id": 3,
      "at": 28.06,
      "ap": 1009.89,
      "rh": 66.07,
      "actualPe": 431.7,
      "pyMamdani": 431.8879,
      "pySugeno": 436.1914
    },
    {
      "id": 4,
      "at": 27.69,
      "ap": 1008.52,
      "rh": 60.93,
      "actualPe": 433.47,
      "pyMamdani": 430.0219,
      "pySugeno": 437.1396
    },
    {
      "id": 5,
      "at": 30.26,
      "ap": 1008.44,
      "rh": 62.1,
      "actualPe": 435.04,
      "pyMamdani": 430.0219,
      "pySugeno": 433.9309
    },
    {
      "id": 6,
      "at": 28.04,
      "ap": 1007.16,
      "rh": 80.38,
      "actualPe": 436.37,
      "pyMamdani": 430.8383,
      "pySugeno": 433.2199
    },
    {
      "id": 7,
      "at": 29.8,
      "ap": 1006.6,
      "rh": 54.43,
      "actualPe": 437.85,
      "pyMamdani": 430.0219,
      "pySugeno": 434.729
    },
    {
      "id": 8,
      "at": 28.08,
      "ap": 1016.16,
      "rh": 58.08,
      "actualPe": 438.83,
      "pyMamdani": 443.6753,
      "pySugeno": 439.5457
    },
    {
      "id": 9,
      "at": 23.26,
      "ap": 1016.98,
      "rh": 76.29,
      "actualPe": 440.37,
      "pyMamdani": 444.9939,
      "pySugeno": 444.3674
    },
    {
      "id": 10,
      "at": 23.23,
      "ap": 1012.87,
      "rh": 75.43,
      "actualPe": 441.85,
      "pyMamdani": 448.3448,
      "pySugeno": 446.0359
    },
    {
      "id": 11,
      "at": 29.33,
      "ap": 1010.76,
      "rh": 53.32,
      "actualPe": 443.15,
      "pyMamdani": 434.0172,
      "pySugeno": 437.5532
    },
    {
      "id": 12,
      "at": 21.71,
      "ap": 1013.24,
      "rh": 63.58,
      "actualPe": 444.91,
      "pyMamdani": 450.5566,
      "pySugeno": 450.6778
    },
    {
      "id": 13,
      "at": 25.08,
      "ap": 1011.1,
      "rh": 64.47,
      "actualPe": 446.9,
      "pyMamdani": 436.5771,
      "pySugeno": 442.461
    },
    {
      "id": 14,
      "at": 18.41,
      "ap": 1009.75,
      "rh": 77.24,
      "actualPe": 448.88,
      "pyMamdani": 461.1259,
      "pySugeno": 455.6358
    },
    {
      "id": 15,
      "at": 24.12,
      "ap": 1011.55,
      "rh": 58.96,
      "actualPe": 450.69,
      "pyMamdani": 440.1877,
      "pySugeno": 445.1475
    },
    {
      "id": 16,
      "at": 21.6,
      "ap": 1017.23,
      "rh": 67.87,
      "actualPe": 453.28,
      "pyMamdani": 450.5815,
      "pySugeno": 451.0938
    },
    {
      "id": 17,
      "at": 18.18,
      "ap": 1020.41,
      "rh": 48.64,
      "actualPe": 455.57,
      "pyMamdani": 457.3547,
      "pySugeno": 463.6177
    },
    {
      "id": 18,
      "at": 17.83,
      "ap": 1025.04,
      "rh": 70.58,
      "actualPe": 458.42,
      "pyMamdani": 469.1019,
      "pySugeno": 457.1612
    },
    {
      "id": 19,
      "at": 14.76,
      "ap": 1026.31,
      "rh": 75.67,
      "actualPe": 461.16,
      "pyMamdani": 478.7813,
      "pySugeno": 463.9568
    },
    {
      "id": 20,
      "at": 14.51,
      "ap": 1017.47,
      "rh": 81.95,
      "actualPe": 463.37,
      "pyMamdani": 478.7128,
      "pySugeno": 464.8708
    },
    {
      "id": 21,
      "at": 15.9,
      "ap": 1007.03,
      "rh": 78.49,
      "actualPe": 465.5,
      "pyMamdani": 456.8548,
      "pySugeno": 462.7653
    },
    {
      "id": 22,
      "at": 14.32,
      "ap": 1023.24,
      "rh": 84.53,
      "actualPe": 467.21,
      "pyMamdani": 480.093,
      "pySugeno": 465.7225
    },
    {
      "id": 23,
      "at": 12.12,
      "ap": 1013.7,
      "rh": 91.27,
      "actualPe": 469.59,
      "pyMamdani": 481.6348,
      "pySugeno": 471.7849
    },
    {
      "id": 24,
      "at": 11.83,
      "ap": 1010.06,
      "rh": 88.14,
      "actualPe": 471.98,
      "pyMamdani": 470.3232,
      "pySugeno": 471.9757
    },
    {
      "id": 25,
      "at": 10.51,
      "ap": 1010.7,
      "rh": 96.29,
      "actualPe": 474.24,
      "pyMamdani": 473.694,
      "pySugeno": 473.9426
    },
    {
      "id": 26,
      "at": 8.99,
      "ap": 1020.52,
      "rh": 91.96,
      "actualPe": 476.09,
      "pyMamdani": 482.1229,
      "pySugeno": 477.1426
    },
    {
      "id": 27,
      "at": 9.08,
      "ap": 1025.07,
      "rh": 81.32,
      "actualPe": 479.02,
      "pyMamdani": 481.1826,
      "pySugeno": 478.8456
    },
    {
      "id": 28,
      "at": 6.57,
      "ap": 1018.24,
      "rh": 74.47,
      "actualPe": 481.46,
      "pyMamdani": 481.6477,
      "pySugeno": 485.2632
    },
    {
      "id": 29,
      "at": 4.93,
      "ap": 1015.65,
      "rh": 71.47,
      "actualPe": 485.01,
      "pyMamdani": 477.314,
      "pySugeno": 490.1487
    },
    {
      "id": 30,
      "at": 5.15,
      "ap": 1012.27,
      "rh": 63.31,
      "actualPe": 495.35,
      "pyMamdani": 479.9517,
      "pySugeno": 493.8321
    }
  ]
};
