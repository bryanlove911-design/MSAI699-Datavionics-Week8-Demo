# Safety, escalation, and human approval

## Human approval

- Every suggestion requires review by an authorized person. The service never approves maintenance or
  return to service, and it never edits work orders.
- `REFER_TO_TECHNICIAN` is an extra escalation. It means the model is uncertain or the request is out of scope.

## When the service refers a report

The service refers a report when any of these are true:

- The decision margin is below the threshold in `model/config.json`.
- The top two chapters are airframe-related chapters that are often coded inconsistently (27, 52, 53, 55, 57) and the margin is below `boundary_margin`.
- At least half of the words are unknown to the model.
- The narrative has no known maintenance words.
- The aircraft family isn't B747, B767, or A320.

## Known failure patterns

- Reports coded with a general chapter (for example, JASC 5100) for work on a specific system.
- Damage at the border between two chapters, such as a door and the surrounding fuselage.
- Repeat reports of one engineering order, which can repeat one error many times.

## Before you rely on a suggestion

1. Read the top three chapters, not only the first.
2. Treat the supporting terms as the model's reasoning, not as evidence about the aircraft.
3. Use current manufacturer data for the work.
