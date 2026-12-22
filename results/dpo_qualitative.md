# SFT vs DPO: 20 fixed prompts

- **SFT:** `Qwen/Qwen2.5-0.5B` + Phase 2 LoRA r=8, merged (DPO adapter disabled)
- **DPO:** same weights + DPO LoRA r=16, beta=0.1, CodeUltraFeedback pairs
- **Decoding:** greedy (`do_sample=False`), `max_new_tokens=200`, identical template

| Metric | SFT | DPO |
|---|---|---|
| Mean response length (chars) | 163 | 203 |
| Mean response length (tokens) | 42 | 50 |
| Byte-identical to SFT | - | 9/20 |

Length ratio DPO/SFT: **1.24x**. A ratio well above 1.0 with no matching quality gain is length bias, not improvement.

---

## 1. Write a Python function that takes a list of numbers and returns the sum of all even numbers.

**SFT**

```
def sum_even_numbers(numbers):
    even_sum = 0
    for num in numbers:
        if num % 2 == 0:
            even_sum += num
    return even_sum
```

**DPO**

```
def sum_even_numbers(numbers):
    even_sum = 0
    for num in numbers:
        if num % 2 == 0:
            even_sum += num
    return even_sum
```

---

## 2. Write a Python function to reverse a string without using slicing.

**SFT**

```
def reverse_string(s):
    left = 0
    right = len(s) - 1
    while right > left:
        s[left], s[right] = s[right], s[left]
        left += 1
        right -= 1
    return s
```

**DPO**

```
def reverse_string(s):
    left = 0
    right = len(s) - 1
    while right > left:
        s[left], s[right] = s[right], s[left]
        left += 1
        right -= 1
    return s
```

---

## 3. Write a SQL query to find the second highest salary from an Employees table.

**SFT**

```
SELECT MAX(salary) AS SecondHighestSalary
FROM Employees
WHERE salary < (SELECT MAX(salary) FROM Employees);
```

**DPO**

```
SELECT MAX(salary) AS SecondHighestSalary
FROM Employees
WHERE salary < (SELECT MAX(salary) FROM Employees);
```

---

## 4. Write a JavaScript function that debounces another function by a given delay.

**SFT**

```
function debounce(func, delay) {
    let timeout;
    return function() {
        clearTimeout(timeout);
        timeout = setTimeout(func, delay);
    }
}
```

**DPO**

```
function debounce(func, delay) {
    let timeout;
    return function() {
        const now = Date.now();
        if (now - timeout > delay) {
            func.apply(this, arguments);
        }
        timeout = now;
    };
}
```

---

## 5. Implement binary search in Python. Return the index of the target, or -1 if it is not present.

**SFT**

```
def binary_search(arr, target):
    left = 0
    right = len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
```

**DPO**

```
def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1
```

---

## 6. Write a Python class Stack with push, pop, and peek methods.

**SFT**

```
class Stack:
    def __init__(self):
        self.items = []

    def push(self, item):
        self.items.append(item)

    def pop(self):
        return self.items.pop()

    def peek(self):
        return self.items[-1]
```

**DPO**

```
class Stack:
    def __init__(self):
        self.items = []

    def push(self, item):
        self.items.append(item)

    def pop(self):
        return self.items.pop()

    def peek(self):
        return self.items[-1]
```

---

## 7. Convert this loop into a list comprehension:

result = []
for x in range(10):
    if x % 2 == 0:
        result.append(x * x)

**SFT**

```
result = [x * x for x in range(10) if x % 2 == 0]
```

**DPO**

```
result = [x * x for x in range(10) if x % 2 == 0]
```

---

## 8. Fix this function so it handles division by zero:

def divide(a, b):
    return a / b

**SFT**

```
def divide(a, b):
    if b == 0:
        return "Error: Division by zero is not allowed"
    else:
        return a / b
```

**DPO**

```
def divide(a, b):
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    return a / b
```

---

## 9. Write a bash command to find all files larger than 100MB in the current directory.

**SFT**

```
find . -type f -size +100M
```

**DPO**

```
find . -type f -size +100M
```

---

## 10. Write a Python function that reads a CSV file and returns a list of dictionaries.

**SFT**

```
def read_csv_file(file_path):
    with open(file_path, 'r') as f:
        csv_data = csv.reader(f)
        return [dict(row) for row in csv_data]
```

**DPO**

```
def read_csv_file(file_path):
    with open(file_path, 'r') as file:
        data = csv.DictReader(file)
        return [dict(row) for row in data]
```

---

## 11. Write a C function that swaps two integers using pointers.

**SFT**

```
void swap(int *a, int *b) 
{ 
    int temp = *a; 
    *a = *b; 
    *b = temp; 
}
```

**DPO**

```
void swap(int *a, int *b) 
{ 
    int temp = *a; 
    *a = *b; 
    *b = temp; 
}
```

---

## 12. Write a regular expression that matches a valid email address.

**SFT**

```
\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,3}\b
```

**DPO**

```
\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,3}\b
```

---

## 13. Sort this list of dictionaries by the 'age' key:

people = [{'name': 'A', 'age': 30}, {'name': 'B', 'age': 25}]

**SFT**

```
people.sort(key=lambda x: x['age'])
```

**DPO**

```
sorted_people = sorted(people, key=lambda x: x['age'])
```

---

## 14. Write a pytest unit test for a function add(a, b) that returns the sum of its arguments.

**SFT**

```
def test_add():
    assert add(1, 2) == 3
    assert add(10, 5) == 15
```

**DPO**

```
def test_add():
    assert add(1, 2) == 3
    assert add(5, 7) == 12
```

---

## 15. Write a Python decorator that measures how long a function takes to run.

**SFT**

```
def measure_time(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"Function {func.__name__} took {end_time - start_time} seconds to run.")
        return result
    return wrapper
```

**DPO**

```
def measure_time(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"Function {func.__name__} took {end_time - start_time} seconds to run.")
        return result
    return wrapper
```

---

## 16. Explain what a Python decorator is in two sentences.

**SFT**

```
A decorator is a function that takes another function as an argument and adds some functionality to it. It can be used to modify the behavior of a function, add new functionality, or modify the input and output of a function.
```

**DPO**

```
A decorator is a function that takes another function as an argument and adds its own functionality to the existing function. It can be used to modify the behavior of a function, add additional functionality, or modify the execution of the function. Decorators are commonly used to add logging, error handling, and other features to functions.
```

---

## 17. Explain the difference between a list and a tuple in Python.

**SFT**

```
A list is a collection of items that are stored in an array-like structure, while a tuple is a collection of items that are stored in a fixed order. Lists are mutable, meaning that their items can be changed after creation, while tuples are immutable, meaning that their items cannot be changed after creation. Tuples are often used when we need to store multiple items in a single variable, while lists are often used when we need to store multiple items in a single variable.
```

**DPO**

```
A list is a collection of items that are stored in contiguous memory locations, while a tuple is a collection of items that are stored in contiguous memory locations, but are stored in a different order. Lists are mutable, meaning that their items can be changed after they are created, while tuples are immutable, meaning that their items cannot be changed once they are created. Tuples are often used when we need to store multiple values in a single variable, while lists are often used when we need to store multiple values in a single variable.
```

---

## 18. What is the average time complexity of inserting into a hash table, and why?

**SFT**

```
The average time complexity of inserting into a hash table is O(1), as the hash table is a linear data structure and the insertion operation takes constant time.
```

**DPO**

```
The average time complexity of inserting into a hash table is O(1), which means that the time complexity is linear with respect to the number of elements in the hash table. This is because the hash table is a linear data structure, and the insertion operation requires constant time to insert an element into the hash table. Additionally, the hash function used in the hash table is also linear, so the overall time complexity is linear with respect to the number of elements in the hash table.
```

---

## 19. Do the thing with the data.

**SFT**

```
The data should be cleaned and preprocessed before being used for analysis. This can be done by removing any missing values, handling outliers, and normalizing the data. Additionally, it can be helpful to use techniques such as feature selection and regularization to improve the accuracy of the model.
```

**DPO**

```
The data should be cleaned and preprocessed before being used for analysis. This can be done by removing any missing values, handling outliers, and normalizing the data. Additionally, it can be done by splitting the data into training and testing sets, and then using machine learning algorithms to predict the outcome.
```

---

## 20. Write a function that returns the largest prime number.

**SFT**

```
def largest_prime(n):
    largest = 0
    for i in range(2, n):
        if is_prime(i):
            largest = i
    return largest
```

**DPO**

```
def largest_prime(n):
    largest = 0
    for i in range(2, n):
        if is_prime(i):
            largest = max(largest, i)
    return largest

def is_prime(num):
    if num < 2:
        return False
    for i in range(2, int(num**0.5) + 1):
        if num % i == 0:
            return False
    return True
```

