## ADDED Requirements

### Requirement: Result area height adapts to output count
The inference dialog result scroll area height SHALL adapt to the number of output features, with a minimum of 80px and a maximum of 220px.

#### Scenario: Single output regression
- **WHEN** the model has 1 output feature and is a regression model
- **THEN** the result scroll area height is calculated as `max(80, min(220, (1 + 1) * 44)) = 88px`

#### Scenario: Single output classification
- **WHEN** the model has 1 output feature and is a classification model
- **THEN** the result scroll area of 88px accommodates both the prediction row (~44px) and the confidence row (~36px) without overlap

#### Scenario: Multiple outputs within limit
- **WHEN** the model has 3 output features
- **THEN** the result scroll area height is `max(80, min(220, (3 + 1) * 44)) = 176px`, fitting all 3 result rows

#### Scenario: Many outputs exceed limit
- **WHEN** the model has 6 or more output features (content exceeds 220px)
- **THEN** the result scroll area height is capped at 220px and the CTkScrollableFrame enables scrolling

### Requirement: Input area has minimum height
The inference dialog input scroll area height SHALL have a minimum of 58px to prevent collapse when few input features are selected.

#### Scenario: Single input feature
- **WHEN** the model has 1 input feature
- **THEN** the input scroll area height is `max(58, ((1 + 1) // 2) * 52 + 6) = 58px`

#### Scenario: Zero input features (clustering/dim-reduction)
- **WHEN** the model type is clustering or dimensionality reduction (output_feats is empty)
- **THEN** the input scroll area height is at least 58px

### Requirement: Window height follows content
The inference dialog window total height SHALL be calculated from the adaptive area heights, with a minimum of 420px.

#### Scenario: Few parameters produce compact window
- **WHEN** the model has 1 input and 1 output
- **THEN** the window height is approximately 416px (vs previously ~508px), making the result area proportional to content

#### Scenario: Many parameters produce taller window
- **WHEN** the model has 8 input and 5 output features
- **THEN** the window height is approximately 704px, with both input and result areas at or near the 220px scroll cap
