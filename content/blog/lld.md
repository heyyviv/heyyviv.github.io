+++
title = "Low-Level Design"
slug = "lld"
date = "2026-12-07T12:00:00+05:30"
description = "LLD for interviews: OOP pillars, class relationships, SOLID and core design patterns with runnable Python, plus concurrency and an interview playbook."
tags = ["blog","lld","design","notes"]
+++

## 1. Class

A class is a definition that describes what information an object holds and what operations it can perform. It acts as a template for creating objects that share the same structure and behavior.

- **Holds:** information (fields)
- **Does:** operations (methods)
- **Role:** template for objects

---

## 2. Object

An object represents a particular instance of a class with its own state and identity.

- **State:** its own field values
- **Identity:** distinct from every other object, even one with the same state

---

## 3. Creating and initializing objects

Most object-oriented languages provide a way to create instances of a class and initialize their state. This initialization is commonly handled through a constructor or a similar mechanism.

- **Constructor:** sets up a new object's starting state

---

## 4. Instance members vs class-level (static) members

### Instance members

So far, we've discussed fields and methods associated with individual objects. These are commonly called instance members.

For example, the occupancy status belongs to a particular parking spot, so each object maintains its own value.

### Class-level (static) members

Many object-oriented languages also support class-level members, which are associated with the class rather than individual instances. These are often called static members.

For example, we might define a class-level constant representing the maximum supported parking spot ID length. This value applies to every parking spot, so there's no need to maintain it separately for each instance.

Class-level methods are also useful for operations that don't depend on an individual object's state.

### Quick comparison

| | Instance member | Static member |
|---|---|---|
| Belongs to | Each object | The class |
| Copies | One per object | One shared |
| Parking spot example | Occupancy status | Max spot ID length |
| Methods | Use the object's state | Don't need any object's state |

---

## 5. Enum

An enum, short for enumeration, is a type that represents a predefined set of named values.

- **Values:** fixed, named, known up front

An enum defines the possible states, but it doesn't automatically control how an object moves between those states.

- **Limit:** lists states, doesn't enforce transitions between them

```java
public enum BookingStatus {
    PENDING_PAYMENT,
    CONFIRMED,
    CANCELLED,
    COMPLETED
}
```

Enums are a good choice when we have a small, well-defined set of values that are known in advance and change relatively infrequently, like booking status and payment status.

- **Use when:** small, fixed, rarely changing set of values (booking status, payment status)

---

## 6. Interface

An interface defines a contract that specifies what operations an implementing type must support, without requiring a particular implementation.

- **Says:** *what* operations must exist
- **Doesn't say:** *how* they are implemented

The interface defines what the operation looks like, including its inputs and outputs, but leaves the implementation details to the concrete payment processors.

- **Example:** payment interface fixes inputs/outputs; each concrete payment processor supplies the logic

An interface typically declares a set of operations that implementing types are expected to provide.

### Interface vs abstract class

Interfaces are often confused with abstract classes, so let's understand the difference.

Both allow us to define common operations that different implementations can provide.

The main difference is their typical purpose:

- An interface focuses on defining a contract.
- An abstract class can define a contract while also providing shared state and reusable implementation logic.

| | Interface | Abstract class |
|---|---|---|
| Defines a contract | Yes | Yes |
| Shared state (fields) | No | Yes |
| Reusable implementation | Not usually (Java `default` methods can add some) | Yes |

---

## 7. OOP fundamentals (the four pillars)

| Pillar | One line | Python tool |
|---|---|---|
| Encapsulation | Keep state and the rules that guard it together; change state only through methods | `_field`, `@property` |
| Abstraction | Show *what* an object does, hide *how* | `abc.ABC`, `@abstractmethod` |
| Inheritance | A child class reuses and extends a parent (is-a) | `class Car(Vehicle)`, `super()` |
| Polymorphism | Same call, different behavior depending on the object | method overriding, duck typing |

### 7.1 Encapsulation

The object owns its state and refuses invalid changes. Callers never set `_occupied` directly.

```python
class ParkingSpot:
    MAX_ID_LENGTH = 10  # class-level (static) constant, shared by all spots

    def __init__(self, spot_id: str):
        if not ParkingSpot.is_valid_id(spot_id):
            raise ValueError(f"invalid spot id: {spot_id!r}")
        self._spot_id = spot_id
        self._occupied = False  # instance state, "private" by convention

    @property
    def spot_id(self) -> str:  # read-only: no setter
        return self._spot_id

    @property
    def is_occupied(self) -> bool:
        return self._occupied

    def park(self) -> None:
        if self._occupied:
            raise RuntimeError(f"spot {self._spot_id} is already occupied")
        self._occupied = True

    def leave(self) -> None:
        if not self._occupied:
            raise RuntimeError(f"spot {self._spot_id} is already free")
        self._occupied = False

    @staticmethod
    def is_valid_id(spot_id: str) -> bool:  # needs no object state -> static
        return 0 < len(spot_id) <= ParkingSpot.MAX_ID_LENGTH


spot = ParkingSpot("A1")
spot.park()
print(spot.is_occupied)  # True
```

- Python has no real `private`. `_x` means "internal, don't touch"; `__x` triggers name mangling (`_ParkingSpot__x`).
- `@staticmethod`: no `self`, no `cls`. `@classmethod`: gets `cls`, often used for alternate constructors (`from_dict`).

**Encapsulation + enum: controlling state transitions.** An enum only lists states (section 5). The class that owns the enum enforces which moves are legal:

```python
from enum import Enum


class BookingStatus(Enum):
    PENDING_PAYMENT = "PENDING_PAYMENT"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"
    COMPLETED = "COMPLETED"


class Booking:
    _ALLOWED = {
        BookingStatus.PENDING_PAYMENT: {BookingStatus.CONFIRMED, BookingStatus.CANCELLED},
        BookingStatus.CONFIRMED: {BookingStatus.COMPLETED, BookingStatus.CANCELLED},
        BookingStatus.CANCELLED: set(),
        BookingStatus.COMPLETED: set(),
    }

    def __init__(self, booking_id: str):
        self.booking_id = booking_id
        self._status = BookingStatus.PENDING_PAYMENT

    @property
    def status(self) -> BookingStatus:
        return self._status

    def _move_to(self, new_status: BookingStatus) -> None:
        if new_status not in Booking._ALLOWED[self._status]:
            raise ValueError(f"cannot go from {self._status.name} to {new_status.name}")
        self._status = new_status

    def confirm(self) -> None:
        self._move_to(BookingStatus.CONFIRMED)

    def cancel(self) -> None:
        self._move_to(BookingStatus.CANCELLED)

    def complete(self) -> None:
        self._move_to(BookingStatus.COMPLETED)


b = Booking("B1")
b.confirm()
b.complete()
try:
    b.cancel()  # COMPLETED -> CANCELLED is not allowed
except ValueError as e:
    print(e)
```

### 7.2 Abstraction

Callers depend on the abstract idea ("something that can pay"), not on a concrete class. An ABC cannot be instantiated, and a subclass that misses an abstract method cannot be instantiated either.

```python
from abc import ABC, abstractmethod


class PaymentProcessor(ABC):
    @abstractmethod
    def pay(self, booking_id: str, amount: float) -> bool:
        """Charge amount for booking_id. Return True on success."""


class CardProcessor(PaymentProcessor):
    def pay(self, booking_id: str, amount: float) -> bool:
        print(f"card charged {amount} for {booking_id}")
        return True


# PaymentProcessor()  -> TypeError: can't instantiate abstract class
CardProcessor().pay("B1", 250.0)
```

**Interface vs abstract class in Python:** Python has no `interface` keyword. An ABC with only abstract methods acts as an interface; an ABC with fields and concrete methods is an abstract class. `typing.Protocol` gives a structural interface (no inheritance needed, checked by type checkers).

```python
from abc import ABC, abstractmethod


class Notifier(ABC):  # abstract class: contract + shared state + shared logic
    def __init__(self, sender: str):
        self.sender = sender  # shared state

    def notify(self, to: str, msg: str) -> None:  # shared, reusable logic
        self._send(to, f"[{self.sender}] {msg}")

    @abstractmethod
    def _send(self, to: str, text: str) -> None: ...


class EmailNotifier(Notifier):
    def _send(self, to: str, text: str) -> None:
        print(f"email to {to}: {text}")


class SmsNotifier(Notifier):
    def _send(self, to: str, text: str) -> None:
        print(f"sms to {to}: {text}")


EmailNotifier("ParkingApp").notify("a@x.com", "booking confirmed")
```

### 7.3 Inheritance

Child is-a parent. Reuse the parent's code, override what differs, call the parent with `super()`.

```python
class Vehicle:
    def __init__(self, plate: str):
        self.plate = plate

    def wheels(self) -> int:
        return 4

    def describe(self) -> str:
        return f"{type(self).__name__} {self.plate} with {self.wheels()} wheels"


class Car(Vehicle):
    pass  # inherits everything


class Bike(Vehicle):
    def wheels(self) -> int:  # override
        return 2


class Truck(Vehicle):
    def __init__(self, plate: str, axles: int):
        super().__init__(plate)  # reuse parent init
        self.axles = axles

    def wheels(self) -> int:
        return self.axles * 4


for v in [Car("KA01"), Bike("KA02"), Truck("KA03", 3)]:
    print(v.describe())
```

- Types: single, multilevel (`A -> B -> C`), hierarchical (many children, one parent), multiple (`class C(A, B)`).
- Multiple inheritance: Python resolves methods with the MRO (C3 linearization). Check with `C.__mro__`.
- Keep hierarchies shallow. Prefer composition when the relation is not a true is-a (see 9.7).

### 7.4 Polymorphism

One call site, many behaviors. The caller doesn't check types.

```python
from abc import ABC, abstractmethod


class PaymentProcessor(ABC):
    @abstractmethod
    def pay(self, booking_id: str, amount: float) -> bool: ...


class CardProcessor(PaymentProcessor):
    def pay(self, booking_id: str, amount: float) -> bool:
        print(f"card: {amount} for {booking_id}")
        return True


class UpiProcessor(PaymentProcessor):
    def pay(self, booking_id: str, amount: float) -> bool:
        print(f"upi: {amount} for {booking_id}")
        return True


def checkout(processor: PaymentProcessor, booking_id: str, amount: float) -> bool:
    return processor.pay(booking_id, amount)  # no if/else on type


for p in [CardProcessor(), UpiProcessor()]:
    checkout(p, "B1", 100.0)
```

- **Runtime polymorphism (overriding):** child redefines a parent method, as above.
- **Compile-time polymorphism (overloading):** Python doesn't support multiple methods with the same name; use default args, `*args`, or `functools.singledispatchmethod`.
- **Duck typing:** any object with a `pay` method works, even without inheriting. "If it walks like a duck…"
- **Operator overloading:** dunder methods like `__eq__`, `__lt__`, `__add__`, `__str__`.

---

## 8. Class relationships

| Relationship | Meaning | Lifetime | UML | Example |
|---|---|---|---|---|
| Association | knows-a / uses-a, long-lived reference | independent | `A —— B` | Ticket refers to a Vehicle |
| Aggregation | has-a, part can exist alone | part outlives whole | `A ◇—— B` | ParkingLot has Attendants |
| Composition | owns-a, part can't exist alone | part dies with whole | `A ◆—— B` | ParkingLevel owns its Spots |
| Dependency | uses temporarily (parameter / local) | no stored reference | `A - - -> B` | BookingService.checkout uses a PaymentProcessor |
| Inheritance (generalization) | is-a | — | `A ——▷ B` | Car is a Vehicle |
| Realization | implements an interface | — | `A - - -▷ B` | CardProcessor implements PaymentProcessor |

Strength, weakest to strongest: dependency < association < aggregation < composition.

```python
class Vehicle:
    def __init__(self, plate: str):
        self.plate = plate


class Attendant:
    def __init__(self, name: str):
        self.name = name


class Spot:
    def __init__(self, spot_id: str):
        self.spot_id = spot_id


# Composition: the level CREATES and OWNS its spots; no level, no spots.
class ParkingLevel:
    def __init__(self, level_no: int, num_spots: int):
        self.level_no = level_no
        self.spots = [Spot(f"L{level_no}-{i}") for i in range(num_spots)]


# Aggregation: attendants are created OUTSIDE and passed in; they survive the lot.
class ParkingLot:
    def __init__(self, name: str, attendants: list[Attendant]):
        self.name = name
        self.levels = [ParkingLevel(n, 3) for n in range(2)]  # composition
        self.attendants = attendants  # aggregation


# Association: the ticket keeps a long-lived reference to a vehicle it didn't create.
class Ticket:
    def __init__(self, ticket_id: str, vehicle: Vehicle, spot: Spot):
        self.ticket_id = ticket_id
        self.vehicle = vehicle
        self.spot = spot


# Dependency: the receipt printer is only used inside the method, never stored.
class ReceiptPrinter:
    def print_receipt(self, ticket: Ticket) -> None:
        print(f"ticket {ticket.ticket_id}: {ticket.vehicle.plate} at {ticket.spot.spot_id}")


class ExitGate:
    def release(self, ticket: Ticket, printer: ReceiptPrinter) -> None:
        printer.print_receipt(ticket)


staff = [Attendant("Ravi"), Attendant("Asha")]
lot = ParkingLot("Central", staff)
car = Vehicle("KA01AB1234")
ticket = Ticket("T1", car, lot.levels[0].spots[0])
ExitGate().release(ticket, ReceiptPrinter())

del lot  # the levels and spots go with it (composition)
print(staff[0].name)  # attendants still exist (aggregation)
```

Interview tip: say *who creates* the part and *whether it can live without the whole*. That is what separates aggregation from composition.

---

## 9. Design principles

### 9.1 S — Single Responsibility Principle

A class should have one reason to change.

```python
# Bad: one class calculates, formats and saves. Three reasons to change.
class InvoiceBad:
    def __init__(self, amount: float):
        self.amount = amount

    def total(self) -> float:
        return self.amount * 1.18

    def to_text(self) -> str:
        return f"Total: {self.total():.2f}"

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_text())


# Good: each class has one job.
class Invoice:
    def __init__(self, amount: float, tax_rate: float = 0.18):
        self.amount = amount
        self.tax_rate = tax_rate

    def total(self) -> float:
        return self.amount * (1 + self.tax_rate)


class InvoiceFormatter:
    def to_text(self, invoice: Invoice) -> str:
        return f"Total: {invoice.total():.2f}"


class InvoiceRepository:
    def save(self, text: str, path: str) -> None:
        with open(path, "w") as f:
            f.write(text)


print(InvoiceFormatter().to_text(Invoice(100)))  # Total: 118.00
```

### 9.2 O — Open/Closed Principle

Open for extension, closed for modification. Add new behavior by adding a class, not by editing an `if/elif` chain.

```python
from abc import ABC, abstractmethod


# Bad: every new vehicle type means editing this function.
def fee_bad(vehicle_type: str, hours: int) -> int:
    if vehicle_type == "car":
        return 20 * hours
    elif vehicle_type == "bike":
        return 10 * hours
    raise ValueError(vehicle_type)


# Good: new vehicle type = new class; existing code untouched.
class FeeStrategy(ABC):
    @abstractmethod
    def fee(self, hours: int) -> int: ...


class CarFee(FeeStrategy):
    def fee(self, hours: int) -> int:
        return 20 * hours


class BikeFee(FeeStrategy):
    def fee(self, hours: int) -> int:
        return 10 * hours


class TruckFee(FeeStrategy):  # added later, nothing else changed
    def fee(self, hours: int) -> int:
        return 50 * hours


def total_fee(strategy: FeeStrategy, hours: int) -> int:
    return strategy.fee(hours)


print(total_fee(TruckFee(), 3))  # 150
```

### 9.3 L — Liskov Substitution Principle

A subclass must work anywhere its parent works, without surprising the caller. No overriding a method just to throw "not supported".

```python
from abc import ABC, abstractmethod


# Bad: Penguin is a Bird but breaks fly(); code that loops over birds crashes.
class BirdBad:
    def fly(self) -> str:
        return "flying"


class PenguinBad(BirdBad):
    def fly(self) -> str:
        raise NotImplementedError("penguins can't fly")


# Good: only birds that can fly promise fly().
class Bird(ABC):
    @abstractmethod
    def move(self) -> str: ...


class FlyingBird(Bird):
    def move(self) -> str:
        return self.fly()

    def fly(self) -> str:
        return "flying"


class Sparrow(FlyingBird):
    pass


class Penguin(Bird):
    def move(self) -> str:
        return "swimming"


for bird in [Sparrow(), Penguin()]:
    print(bird.move())
```

Classic example: `Square(Rectangle)` breaks LSP if setting width also changes height.

### 9.4 I — Interface Segregation Principle

Clients shouldn't be forced to depend on methods they don't use. Prefer several small interfaces over one fat one.

```python
from abc import ABC, abstractmethod


# Bad: a basic printer must implement scan() and fax() it can't do.
class MachineBad(ABC):
    @abstractmethod
    def print_doc(self, doc: str) -> None: ...

    @abstractmethod
    def scan(self) -> str: ...

    @abstractmethod
    def fax(self, doc: str) -> None: ...


# Good: small interfaces, combine only what you need.
class Printer(ABC):
    @abstractmethod
    def print_doc(self, doc: str) -> None: ...


class Scanner(ABC):
    @abstractmethod
    def scan(self) -> str: ...


class BasicPrinter(Printer):
    def print_doc(self, doc: str) -> None:
        print(f"printing {doc}")


class OfficeMachine(Printer, Scanner):
    def print_doc(self, doc: str) -> None:
        print(f"printing {doc}")

    def scan(self) -> str:
        return "scanned page"


BasicPrinter().print_doc("ticket")
print(OfficeMachine().scan())
```

### 9.5 D — Dependency Inversion Principle

High-level code depends on abstractions, not concrete classes. Pass dependencies in (dependency injection) instead of creating them inside.

```python
from abc import ABC, abstractmethod


class PaymentProcessor(ABC):
    @abstractmethod
    def pay(self, booking_id: str, amount: float) -> bool: ...


class CardProcessor(PaymentProcessor):
    def pay(self, booking_id: str, amount: float) -> bool:
        print(f"card: {amount} for {booking_id}")
        return True


class FakeProcessor(PaymentProcessor):  # for tests
    def __init__(self):
        self.calls = []

    def pay(self, booking_id: str, amount: float) -> bool:
        self.calls.append((booking_id, amount))
        return True


# Bad: BookingServiceBad hard-codes CardProcessor; can't swap or test.
class BookingServiceBad:
    def __init__(self):
        self.processor = CardProcessor()


# Good: depends on the abstraction, injected from outside.
class BookingService:
    def __init__(self, processor: PaymentProcessor):
        self.processor = processor

    def book(self, booking_id: str, amount: float) -> bool:
        return self.processor.pay(booking_id, amount)


BookingService(CardProcessor()).book("B1", 99.0)

fake = FakeProcessor()
BookingService(fake).book("B2", 10.0)
print(fake.calls)  # [('B2', 10.0)]
```

### 9.6 DRY, KISS, YAGNI

| Principle | Meaning | Interview signal |
|---|---|---|
| DRY — Don't Repeat Yourself | One source of truth for each piece of knowledge | Pull repeated logic into a method/class |
| KISS — Keep It Simple | Simplest design that meets the requirements | Don't add patterns you can't justify |
| YAGNI — You Aren't Gonna Need It | Don't build for imagined future needs | Say "I'd add X later if needed" instead of building it |

```python
# DRY: one place knows the hourly rates.
RATES = {"car": 20, "bike": 10}


def fee(vehicle_type: str, hours: int) -> int:
    return RATES[vehicle_type] * hours


print(fee("car", 2), fee("bike", 2))  # 40 20
```

### 9.7 Composition over inheritance

Build behavior by combining objects (has-a) instead of deep class trees (is-a). Swappable at runtime, no class explosion.

```python
# Inheritance explosion: ElectricCar, PetrolCar, ElectricBike, PetrolBike, ...
# Composition: a vehicle HAS an engine; swap engines freely.
class Engine:
    def start(self) -> str:
        raise NotImplementedError


class PetrolEngine(Engine):
    def start(self) -> str:
        return "vroom"


class ElectricEngine(Engine):
    def start(self) -> str:
        return "hum"


class Vehicle:
    def __init__(self, plate: str, engine: Engine):
        self.plate = plate
        self.engine = engine

    def start(self) -> str:
        return f"{self.plate}: {self.engine.start()}"


car = Vehicle("KA01", PetrolEngine())
print(car.start())  # KA01: vroom
car.engine = ElectricEngine()  # changed at runtime
print(car.start())  # KA01: hum
```

### 9.8 Program to an interface, Law of Demeter

- **Program to an interface:** type your fields and parameters as the abstraction (`PaymentProcessor`), not the concrete class (`CardProcessor`). This is what makes 7.4 and 9.5 work.
- **Law of Demeter (talk to friends, not strangers):** avoid chains like `lot.levels[0].spots[3].park()`. Ask the object to do it: `lot.park(vehicle)`.

### Quick revision: SOLID

| Letter | Principle | One line |
|---|---|---|
| S | Single Responsibility | One reason to change |
| O | Open/Closed | Extend by adding, not editing |
| L | Liskov Substitution | Child usable wherever parent is |
| I | Interface Segregation | Small, focused interfaces |
| D | Dependency Inversion | Depend on abstractions, inject them |

---

## 10. Design patterns that actually come up

You don't need all 23 Gang of Four patterns. These eight cover almost every LLD round. Name a pattern only when it solves a problem you can point at.

| Pattern | Use when | Typical LLD spot |
|---|---|---|
| Strategy | Swap an algorithm at runtime | Fee calculation, spot allocation, payment (see 9.2) |
| State | Behavior depends on current state; legal transitions | Booking, vending machine, elevator (see 7.1 `Booking`) |
| Factory | Caller shouldn't know which concrete class to build | Create a vehicle/processor from a type string |
| Singleton | Exactly one shared instance | ParkingLot, config, ID generator |
| Observer | Many listeners react to one event | Notify users when a spot frees up / order ships |
| Builder | Object with many optional fields | Building a `Pizza`, `HttpRequest`, search query |
| Decorator | Add behavior without changing the class | Add-ons on a coffee, logging/retry around a service |
| Adapter | Make a third-party API fit your interface | Wrap an external payment gateway |

### 10.1 Factory

```python
from abc import ABC, abstractmethod


class PaymentProcessor(ABC):
    @abstractmethod
    def pay(self, amount: float) -> str: ...


class CardProcessor(PaymentProcessor):
    def pay(self, amount: float) -> str:
        return f"card {amount}"


class UpiProcessor(PaymentProcessor):
    def pay(self, amount: float) -> str:
        return f"upi {amount}"


class PaymentFactory:
    _registry = {"card": CardProcessor, "upi": UpiProcessor}

    @classmethod
    def create(cls, method: str) -> PaymentProcessor:
        try:
            return cls._registry[method]()
        except KeyError:
            raise ValueError(f"unknown payment method: {method}") from None


print(PaymentFactory.create("upi").pay(50))  # upi 50
```

### 10.2 Singleton (thread-safe)

```python
import threading


class ParkingLot:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:  # double-checked locking
                    cls._instance = super().__new__(cls)
        return cls._instance


assert ParkingLot() is ParkingLot()
print("same instance")
```

Staff-level note: say the downside out loud. Singletons are global state, which makes testing harder. In real code you usually create one instance at startup and inject it (9.5). Using Singleton in the interview is fine, as long as you mention the trade-off.

### 10.3 Observer

```python
from abc import ABC, abstractmethod


class Observer(ABC):
    @abstractmethod
    def update(self, event: str) -> None: ...


class DisplayBoard(Observer):
    def update(self, event: str) -> None:
        print(f"board: {event}")


class AppUser(Observer):
    def __init__(self, name: str):
        self.name = name

    def update(self, event: str) -> None:
        print(f"push to {self.name}: {event}")


class SpotAvailability:  # the subject
    def __init__(self):
        self._observers: list[Observer] = []

    def subscribe(self, o: Observer) -> None:
        self._observers.append(o)

    def unsubscribe(self, o: Observer) -> None:
        self._observers.remove(o)

    def spot_freed(self, spot_id: str) -> None:
        for o in self._observers:
            o.update(f"spot {spot_id} is free")


subject = SpotAvailability()
subject.subscribe(DisplayBoard())
subject.subscribe(AppUser("asha"))
subject.spot_freed("L1-3")
```

### 10.4 Builder

```python
class Pizza:
    def __init__(self, size: str, cheese: bool, toppings: list[str]):
        self.size, self.cheese, self.toppings = size, cheese, toppings

    def __repr__(self) -> str:
        return f"Pizza({self.size}, cheese={self.cheese}, toppings={self.toppings})"


class PizzaBuilder:
    def __init__(self, size: str):
        self._size = size
        self._cheese = False
        self._toppings: list[str] = []

    def with_cheese(self) -> "PizzaBuilder":
        self._cheese = True
        return self  # returning self enables chaining

    def add(self, topping: str) -> "PizzaBuilder":
        self._toppings.append(topping)
        return self

    def build(self) -> Pizza:
        if self._size not in {"S", "M", "L"}:
            raise ValueError("bad size")  # validate once, at build time
        return Pizza(self._size, self._cheese, list(self._toppings))


print(PizzaBuilder("L").with_cheese().add("olive").add("corn").build())
```

In Python, keyword arguments with defaults (or a `@dataclass`) often replace Builder. Say that in the interview; it shows you know the language.

### 10.5 Decorator

```python
from abc import ABC, abstractmethod


class Coffee(ABC):
    @abstractmethod
    def cost(self) -> int: ...

    @abstractmethod
    def desc(self) -> str: ...


class Espresso(Coffee):
    def cost(self) -> int:
        return 100

    def desc(self) -> str:
        return "espresso"


class AddOn(Coffee):  # wraps another Coffee, is also a Coffee
    def __init__(self, inner: Coffee):
        self.inner = inner


class Milk(AddOn):
    def cost(self) -> int:
        return self.inner.cost() + 20

    def desc(self) -> str:
        return self.inner.desc() + " + milk"


class Caramel(AddOn):
    def cost(self) -> int:
        return self.inner.cost() + 30

    def desc(self) -> str:
        return self.inner.desc() + " + caramel"


c = Caramel(Milk(Espresso()))
print(c.desc(), c.cost())  # espresso + milk + caramel 150
```

### 10.6 Adapter

```python
from abc import ABC, abstractmethod


class PaymentProcessor(ABC):
    @abstractmethod
    def pay(self, booking_id: str, amount: float) -> bool: ...


class StripeLikeSdk:  # third-party: different method name, amount in cents
    def create_charge(self, cents: int, reference: str) -> dict:
        return {"status": "succeeded", "ref": reference, "cents": cents}


class StripeAdapter(PaymentProcessor):
    def __init__(self, sdk: StripeLikeSdk):
        self.sdk = sdk

    def pay(self, booking_id: str, amount: float) -> bool:
        result = self.sdk.create_charge(round(amount * 100), booking_id)
        return result["status"] == "succeeded"


print(StripeAdapter(StripeLikeSdk()).pay("B1", 12.5))  # True
```

---

## 11. Concurrency: the follow-up that separates levels

Almost every LLD round ends with "what if two users do this at the same time?" Two cars must never get the same spot, and two people must never book the same seat.

```python
import threading


class Spot:
    def __init__(self, spot_id: str):
        self.spot_id = spot_id
        self.occupied = False


class SpotAllocator:
    def __init__(self, spots: list[Spot]):
        self._spots = spots
        self._lock = threading.Lock()

    def allocate(self) -> Spot | None:
        with self._lock:  # check-then-act must be atomic
            for s in self._spots:
                if not s.occupied:
                    s.occupied = True
                    return s
            return None


allocator = SpotAllocator([Spot(f"S{i}") for i in range(5)])
got: list[str] = []


def worker():
    s = allocator.allocate()
    if s:
        got.append(s.spot_id)


threads = [threading.Thread(target=worker) for _ in range(20)]
for t in threads:
    t.start()
for t in threads:
    t.join()

assert len(got) == len(set(got)) == 5  # no spot handed out twice
print(sorted(got))
```

What to say:

- **The bug is check-then-act.** Reading "is it free?" and writing "taken" must happen as one atomic step.
- **Lock granularity:** one global lock is simple and correct. If it becomes a bottleneck, use a lock per level or per spot.
- **Across machines,** an in-process lock does nothing. Use the database: `UPDATE seats SET status='HELD' WHERE id=? AND status='FREE'` and check the row count (optimistic), or `SELECT ... FOR UPDATE` (pessimistic), or a unique constraint.
- **Seat booking pattern:** HOLD with an expiry, then pay, then CONFIRM. Release expired holds. This is the State pattern again.

---

## 12. LLD interview playbook

### 12.1 The 45-minute flow

| Time | Step | What you produce |
|---|---|---|
| 0–5 min | **Clarify requirements** | 4–6 bullet functional requirements, explicit out-of-scope list |
| 5–10 | **Find entities** | Nouns → classes, enums for fixed states |
| 10–15 | **Relationships + class diagram** | Boxes with key fields/methods, has-a / is-a arrows |
| 15–35 | **Code the core flows** | Interfaces, main classes, 2–3 key methods working end to end |
| 35–40 | **Concurrency + edge cases** | Locks / DB constraints, invalid input, failures |
| 40–45 | **Extensibility** | "To add X, I add one class here", which shows OCP |

### 12.2 Questions to ask first (parking lot example)

- Vehicle types? Spot sizes? Can a bike use a car spot?
- Multiple floors / entry gates? (gates mean concurrency)
- Pricing: flat, hourly, by vehicle type?
- Payment methods? Is lost-ticket handling in scope?
- Do we need persistence, or in-memory only?

Write the answers down and then **design only that**. Interviewers mark you down for building features nobody asked for.

### 12.3 What interviewers are actually scoring

1. **Requirement handling:** you scoped the problem instead of guessing.
2. **Modeling:** right entities, right responsibilities, no god class.
3. **Abstractions in the right places:** interfaces where things vary (payment, pricing, allocation), plain classes where they don't.
4. **Working code:** it runs, the main flow is complete, names are clear.
5. **Extensibility:** a new requirement means adding a class, not rewriting.
6. **Concurrency awareness:** you raise it before they ask.
7. **Communication:** you explain trade-offs as you go.

### 12.4 Mistakes I see most often

- Jumping into code before agreeing on requirements.
- **God class:** a `ParkingLot` that does allocation, pricing, payment and printing. Split by responsibility (SRP).
- Public mutable fields everywhere, so state can become invalid (no encapsulation).
- `if type == ...` chains where polymorphism belongs (OCP).
- Forcing patterns in: a Singleton, a Factory and an Observer on a 40-line problem. Every pattern should answer "what changes here?"
- Deep inheritance trees where composition fits.
- Ignoring failure: payment fails, so what happens to the held spot?
- Going silent. Think out loud.

### 12.5 Python habits that look senior

- `@dataclass` for plain data holders (`Ticket`, `Receipt`); write full classes only where there is behavior.
- `Enum` for statuses and types, never raw strings.
- `abc.ABC` for interfaces; type hints everywhere.
- Raise specific exceptions (`ValueError`, or a custom `SpotUnavailableError`) instead of returning `None` silently.
- Inject dependencies through `__init__` so you can say "and this is testable with a fake".
- Use `uuid.uuid4()` or an `itertools.count()` for IDs.

### 12.6 Questions to practice

| Problem | Key concepts it tests |
|---|---|
| Parking lot | Strategy (pricing/allocation), concurrency on spots, composition |
| Movie ticket booking | Seat hold + expiry, State, concurrency, Observer |
| Elevator system | State, scheduling Strategy, request queues |
| Vending machine | State pattern end to end |
| Splitwise | Modeling balances, Strategy for split types (equal/exact/percent) |
| LRU cache | Hash map + doubly linked list, O(1) ops, thread safety |
| Rate limiter | Token bucket / sliding window as Strategy, concurrency |
| Library management | Entities, relationships, fines, search |
| Chess / Tic-tac-toe | Polymorphism for pieces, move validation, game State |
| Logger | Singleton, Chain of Responsibility for log levels, sinks via Strategy |
| Food delivery / ride sharing | Observer for status updates, matching Strategy, order State |

### 12.7 One-line answers to rapid-fire questions

| Question | Answer |
|---|---|
| Abstraction vs encapsulation? | Abstraction hides *complexity* (what vs how); encapsulation hides *data* and guards it with methods. |
| Interface vs abstract class? | Interface = pure contract; abstract class = contract + shared state/code. |
| Composition vs aggregation? | Composition: part dies with whole, whole creates it. Aggregation: part lives independently, passed in. |
| Overloading vs overriding? | Overloading = same name, different params (not native in Python). Overriding = subclass redefines parent method. |
| Why composition over inheritance? | Looser coupling, change behavior at runtime, avoid class explosion and fragile base classes. |
| `@staticmethod` vs `@classmethod`? | Static gets nothing; classmethod gets `cls`, used for alternate constructors and works with subclasses. |
| `__new__` vs `__init__`? | `__new__` creates the instance; `__init__` initializes it. |
| What is MRO? | Order Python searches classes for a method in multiple inheritance (C3 linearization). |
| Is Python's `_x` private? | No, it's a convention. `__x` mangles the name but is still reachable. |
| When would you NOT use a pattern? | When nothing varies. A pattern adds indirection; it has to pay for itself. |
