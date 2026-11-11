# BİM466 Fuzzy Logic
## Course Project Assignment
### Dataset Based Comparison of Mamdani and Sugeno Fuzzy Inference Systems

| | |
|---|---|
| **Team Structure** | Three students per group |
| **Required Outputs** | Written report, source files, and oral presentation |
| **Presentation Duration** | 10 minutes |

Each group may select any one of the listed project topics. The same topic may be selected by more than one group. Every group must develop its own independent implementation, report, results, and presentation.

---

## 1 Project Framework

The purpose of this project is to design and evaluate two fuzzy inference systems for a numerical prediction problem. Each group will use a public dataset to construct one Mamdani system and one Sugeno system, test both systems under identical conditions, and discuss their relative performance and interpretability.

### 1.1 Group and Topic Selection Rules

- Students will work in groups of three.
- Each group may select any one of the project topics listed in Section 2.
- The same project topic may be selected by more than one group.
- Groups selecting the same topic must work independently and must not share code, fuzzy rules, reports, figures, or presentation files.
- All three students must contribute to the implementation, report, and presentation.
- Every group member is expected to understand the complete project, not only the part assigned to that member.

### 1.2 Required Project Components

- A public dataset with a numerical target variable
- Data analysis and preprocessing
- A Mamdani fuzzy inference system
- A Sugeno fuzzy inference system
- Evaluation of both systems using the same test data
- A comparative analysis supported by metrics, tables, and graphs
- A written report and a 10-minute oral presentation in English

---

## 2 Project Topics and Datasets

Groups may choose any one of the following topics. The recommended variables provide a common starting point; a group may propose different numerical inputs from the same dataset if the selection is clearly justified in the report.

| No. | Project Topic | Recommended Inputs and Target | Official Dataset |
|:---:|:---|:---|:---|
| 1 | Student Performance Prediction | **Inputs:** First-period grade, study time, absences<br>**Target:** Final grade | [UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) |
| 2 | Forest Fire Impact Prediction | **Inputs:** Temperature, relative humidity, wind speed<br>**Target:** Burned area | [UCI Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires) |
| 3 | Air Quality Prediction | **Inputs:** Sensor response, temperature, relative humidity<br>**Target:** CO concentration | [UCI Air Quality](https://archive.ics.uci.edu/dataset/387/air+quality) |
| 4 | Traffic Volume Prediction | **Inputs:** Temperature, rainfall, hour<br>**Target:** Traffic volume | [UCI Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume) |
| 5 | Household Energy Consumption Prediction | **Inputs:** Indoor temperature, humidity, outdoor temperature<br>**Target:** Appliance energy use | [UCI Appliances Energy](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) |
| 6 | Parking Occupancy Prediction | **Inputs:** Parking capacity, hour, day of the week<br>**Target:** Occupancy rate | [UCI Parking Birmingham](https://archive.ics.uci.edu/dataset/482/parking+birmingham) |
| 7 | Water Quality Prediction | **Inputs:** Dissolved oxygen, conductivity, water temperature<br>**Target:** pH value | [UCI Water Quality](https://archive.ics.uci.edu/dataset/733/water+quality+prediction) |
| 8 | Room Occupancy Estimation | **Inputs:** CO2 level, light level, sound level<br>**Target:** Number of occupants | [UCI Room Occupancy](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation) |
| 9 | Bike Rental Demand Prediction | **Inputs:** Temperature, humidity, hour<br>**Target:** Number of rented bikes | [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) |
| 10 | Building Heating Load Prediction | **Inputs:** Relative compactness, surface area, glazing area<br>**Target:** Heating load | [UCI Energy Efficiency](https://archive.ics.uci.edu/dataset/242/energy+efficiency) |
| 11 | Concrete Strength Prediction | **Inputs:** Cement amount, water amount, concrete age<br>**Target:** Compressive strength | [UCI Concrete Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) |
| 12 | Wine Quality Prediction | **Inputs:** Volatile acidity, sulphates, alcohol<br>**Target:** Quality score | [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) |
| 13 | Power Plant Energy Output Prediction | **Inputs:** Temperature, ambient pressure, relative humidity<br>**Target:** Electrical energy output | [UCI Power Plant](https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant) |
| 14 | Real Estate Price Prediction | **Inputs:** House age, distance to MRT, number of stores<br>**Target:** Unit-area house price | [UCI Real Estate](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set) |
| 15 | Airfoil Noise Prediction | **Inputs:** Frequency, angle of attack, air velocity<br>**Target:** Sound pressure level | [UCI Airfoil Self Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) |

---

## 3 Mandatory Technical Requirements

### 3.1 Dataset and Experimental Design

- Dataset use is mandatory, and the official source must be cited.
- Exactly three numerical input variables and one numerical target variable must be used.
- Missing values, outliers, and data types must be examined and reported.
- The data must be divided into 70 percent training data and 30 percent test data using a fixed random seed.
- The test data must not be used to determine membership functions, rules, or Sugeno consequent parameters.
- Input and output ranges must be determined from the training data.
- The same dataset partition, inputs, and antecedent membership functions must be used for both systems.

### 3.2 Fuzzy Input Structure

- Each input must contain at least three linguistic terms, such as Low, Medium, and High.
- Triangular, trapezoidal, or Gaussian membership functions may be used.
- Membership-function type and parameter choices must be justified using the training data.
- A complete 27-rule structure is recommended for three inputs with three linguistic terms.
- The antecedent parts of corresponding Mamdani and Sugeno rules must be identical.

### 3.3 Mamdani System Requirements

- The output must be represented by at least three fuzzy output sets.
- The implication, aggregation, and logical operators must be stated.
- Centroid defuzzification must be used as the primary defuzzification method.
- The complete rule base and at least two input-output surfaces must be presented.

### 3.4 Sugeno System Requirements

- A zero-order or first-order Sugeno structure may be used.
- The consequent type and consequent parameters must be clearly explained.
- Consequent parameters must be determined using only the training data.
- ANFIS may be included as an additional experiment, but it must not replace the manually designed Sugeno system.

### 3.5 Performance Evaluation

Both systems must be evaluated using the same test samples. The following measures and visual results are required:

- Mean Absolute Error MAE
- Root Mean Squared Error RMSE
- Coefficient of Determination R squared
- Average execution time
- Actual and predicted output graph
- Prediction-error or residual graph
- At least two input-output surface graphs for each system
- A comparison table containing at least ten representative test samples

---

## 4 Required Report Structure

The report must be written entirely in English and should be approximately 8 to 12 pages, excluding references and appendices. The following headings must be used.

| Report Heading | Required Content |
|:---|:---|
| **Cover Page** | Course name and code, project title, group number, student names and IDs, instructor name, and submission date. |
| **Abstract** | A 150 to 200 word summary of the problem, dataset, fuzzy systems, evaluation method, and principal findings. |
| **1 Introduction** | Problem definition, project objectives, scope, and limitations. |
| **2 Dataset Description** | Official source, licence, variables, selected inputs, target, descriptive statistics, preprocessing, and train-test partition. |
| **3 Input Selection and Fuzzification** | Rationale for the three inputs, universes of discourse, linguistic terms, membership-function types, and parameters. |
| **4 Mamdani Fuzzy Inference System** | Input and output membership functions, rule base, operators, aggregation, defuzzification, system diagram, and surfaces. |
| **5 Sugeno Fuzzy Inference System** | Antecedent structure, rule base, consequent functions, parameter determination, system diagram, and surfaces. |
| **6 Experimental Design** | Software, libraries, hardware if relevant, random seed, evaluation metrics, and test procedure. |
| **7 Experimental Results** | Mamdani results, Sugeno results, metrics, actual-predicted graphs, residual graphs, sample predictions, and comparison tables. |
| **8 Discussion** | Accuracy, interpretability, surface smoothness, computational cost, membership-function effects, rule effects, advantages, and limitations. |
| **9 Team Member Contributions** | Responsibilities and contribution percentages for all three students. Percentages must total 100 percent. |
| **10 Conclusion** | Main findings and a justified statement about which system is more suitable for the selected problem. |
| **References** | Dataset, articles, books, software, and online resources presented in one consistent citation style. |
| **Appendices** | Complete rule tables, supplementary figures, additional results, and important source-code sections. |

### 4.1 Required Results Table

The report must include a summary table in the following form:

| Evaluation Metric | Mamdani | Sugeno |
|:---|:---:|:---:|
| **MAE** | | |
| **RMSE** | | |
| **R squared** | | |
| **Average Execution Time** | | |

### 4.2 Required Contribution Table

| Team Member | Responsibilities | Contribution |
|:---|:---|:---:|
| **Student 1** | | |
| **Student 2** | | |
| **Student 3** | | |

---

## 5 Required Presentation Structure

The presentation must be prepared and delivered in English. The maximum presentation time is 10 minutes, and all three group members must speak.

| Slide | Heading | Required Content | Time |
|:---:|:---|:---|:---:|
| **1** | Title and Team Members | Project title, group members, and selected dataset. | 0:30 |
| **2** | Problem and Objectives | Problem definition, motivation, and project objectives. | 0:45 |
| **3** | Dataset and Variables | Dataset source, size, selected inputs, and target output. | 1:00 |
| **4** | Preprocessing and Fuzzification | Data preparation, ranges, linguistic terms, and membership functions. | 1:15 |
| **5** | Mamdani System | Output sets, rule base, inference, defuzzification, and surfaces. | 1:30 |
| **6** | Sugeno System | Consequents, rule structure, parameter determination, and surfaces. | 1:30 |
| **7** | Experimental Results | Metrics, actual-predicted graph, errors, and sample predictions. | 2:00 |
| **8** | Mamdani and Sugeno Comparison | Accuracy, interpretability, smoothness, and execution time. | 1:00 |
| **9** | Conclusion and Contributions | Main conclusion and team member contributions. | 0:30 |

### 5.1 Suggested Speaking Distribution

- Student 1 presents the problem, dataset, and preprocessing.
- Student 2 presents the Mamdani system design.
- Student 3 presents the Sugeno system, comparative results, and conclusion.
- All students must be prepared to answer questions about the complete project.

---

## 6 Submission Files

- Project report in PDF format
- Presentation in PPTX or PDF format
- Original dataset or official dataset download information
- Preprocessed dataset
- Complete source code
- MATLAB FIS files if MATLAB is used
- A README file explaining how to run the project
- Team contribution statement

---

## 7 Academic Integrity and Independent Work

The same project topic may be selected by multiple groups; however, every submitted implementation must be independently developed. Groups must not exchange source code, fuzzy rule bases, membership-function parameters, result tables, report text, or presentation files. External sources, software libraries, and datasets must be cited. Each student is responsible for the accuracy and originality of the submitted work.
